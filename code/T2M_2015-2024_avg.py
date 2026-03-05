import os
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
from datetime import datetime
import gc
import psutil
import dask

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / 1024 / 1024
    return f"{mem:.1f} MB"

def safe_open_dataset(file_path):
    """Safely open a NetCDF dataset using dask for lazy loading"""
    print(f"Opening file: {file_path}")
    print(f"Current memory usage: {get_memory_usage()}")
    
    try:
        print("Opening dataset with dask...")
        # Use dask for lazy loading
        ds = xr.open_dataset(file_path, engine='netcdf4', chunks={'time': 1})
        print("Dataset opened successfully")
        return ds
    except Exception as e:
        print(f"Failed to open dataset: {str(e)}")
        raise

def get_year_month_combinations(start_year, end_year):
    """Generate a list of year-month combinations"""
    current_year = datetime.now().year
    end_year = min(end_year, current_year)
    months = [f"{m:02d}" for m in range(1, 13)]
    combinations = []
    
    for year in range(start_year, end_year + 1):
        if year == current_year:
            for month in months:
                if int(month) <= datetime.now().month:
                    combinations.append(f"{year}{month}")
        else:
            for month in months:
                combinations.append(f"{year}{month}")
    
    return combinations

def initialize_output_file(output_file, shape, x_coords, y_coords):
    """Initialize output GeoTIFF file"""
    num_rows, num_cols = shape
    
    # Calculate transform
    grid_west_outer_edge = x_coords[0]
    grid_east_outer_edge = x_coords[-1]
    grid_south_outer_edge = y_coords[0]
    grid_north_outer_edge = y_coords[-1]

    pixel_width = (grid_east_outer_edge - grid_west_outer_edge) / num_cols if num_cols > 0 else 0.0
    pixel_height = (grid_north_outer_edge - grid_south_outer_edge) / num_rows if num_rows > 0 else 0.0
    
    transform = from_origin(
        west=grid_west_outer_edge,
        north=grid_north_outer_edge,
        xsize=pixel_width,
        ysize=pixel_height
    )
    
    with rasterio.open(
        output_file,
        'w',
        driver='GTiff',
        height=num_rows,
        width=num_cols,
        count=2,  # Two bands: running average and count
        dtype='float32',
        crs=CRS.from_epsg(31287),
        transform=transform,
        nodata=np.nan
    ) as dst:
        # Initialize with zeros
        dst.write(np.zeros((num_rows, num_cols), dtype='float32'), 1)  # running average
        dst.write(np.zeros((num_rows, num_cols), dtype='float32'), 2)  # count
        dst.set_band_description(1, "T2M_average")
        dst.set_band_description(2, "count")
    
    return transform

def update_running_average(new_values, output_file):
    """Update running average using the formula: new_avg = (old_avg * old_count + new_value) / new_count"""
    try:
        # Read current state
        with rasterio.open(output_file, 'r') as src:
            current_data = src.read(1)  # running average
            count_data = src.read(2)    # count
        
        # Update count where we have valid new values
        valid_mask = ~np.isnan(new_values)
        count_data[valid_mask] += 1
        
        # Update average using running average formula
        current_data[valid_mask] = (current_data[valid_mask] * (count_data[valid_mask] - 1) + 
                                  new_values[valid_mask]) / count_data[valid_mask]
        
        # Write updated state
        with rasterio.open(output_file, 'r+') as dst:
            dst.write(current_data, 1)
            dst.write(count_data, 2)
        
        del current_data, count_data, valid_mask
        gc.collect()
    except Exception as e:
        print(f"Error in update_running_average: {str(e)}")
        raise

def process_temperature_data(base_path, output_dir, start_year, end_year):
    """Process temperature data and compute running average"""
    print(f"\nStarting temperature processing...")
    print(f"Initial memory usage: {get_memory_usage()}")
    
    output_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, f'T2M_avg_{start_year}_{end_year}_all.tif')
    
    year_month_combinations = get_year_month_combinations(start_year, end_year)
    total_combinations = len(year_month_combinations)
    print(f"Total months to process: {total_combinations}")
    
    transform = None
    
    try:
        for idx, ym_str in enumerate(year_month_combinations, 1):
            year = ym_str[:4]
            month = ym_str[4:]
            
            print(f"\nProcessing month {idx}/{total_combinations}: {year}-{month}")
            print(f"Memory usage at start of month: {get_memory_usage()}")
            
            t2m_file = os.path.join(base_path, "T2M", f"INCAL_HOURLY_T2M_{ym_str}.nc")
            
            if not os.path.exists(t2m_file):
                print(f"File not found: {t2m_file}")
                continue
            
            try:
                with safe_open_dataset(t2m_file) as t2m_ds:
                    if transform is None:
                        x_coords = t2m_ds.x.values
                        y_coords = t2m_ds.y.values
                        shape = (len(y_coords), len(x_coords))
                        print(f"Grid dimensions: {shape[1]}x{shape[0]}")
                        transform = initialize_output_file(output_file, shape, x_coords, y_coords)
                        del x_coords, y_coords
                        gc.collect()
                    
                    total_times = len(t2m_ds.time)
                    
                    # Process each timestep
                    for t in range(total_times):
                        if t % 24 == 0:  # Print progress every 24 hours
                            print(f"Processing hour {t}/{total_times}")
                            print(f"Memory usage: {get_memory_usage()}")
                        
                        try:
                            # Get values for current timestep
                            values = t2m_ds["T2M"].isel(time=t).values
                            
                            # Update running average
                            update_running_average(values, output_file)
                            
                            del values
                            gc.collect()
                        except Exception as e:
                            print(f"Error processing timestep {t}: {str(e)}")
                            continue
                
            except Exception as e:
                print(f"Error processing {year}-{month}: {str(e)}")
                # Try to explicitly close the dataset
                try:
                    t2m_ds.close()
                except:
                    pass
                continue
            finally:
                gc.collect()
                print(f"Memory usage after month completion: {get_memory_usage()}")
    
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        raise
    finally:
        gc.collect()
    
    print(f"\nProcessing complete. Final memory usage: {get_memory_usage()}")

def main():
    # Raw data paths
    base_path = "/Volumes/Expansion/Austria/PET/raw"
    output_dir = "data"
    
    # Process data from 2015 to current year
    process_temperature_data(base_path, output_dir, 2015, datetime.now().year)

if __name__ == "__main__":
    main() 