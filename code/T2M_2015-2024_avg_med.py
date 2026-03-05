import os
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
import pandas as pd
from datetime import datetime
import time
import gc
import dask
from tqdm import tqdm

def save_as_geotiff(data, x_coords, y_coords, output_path, variable_name):
    """Save the data as a GeoTIFF file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    num_cols = data.shape[1]
    num_rows = data.shape[0]
    
    grid_west_outer_edge = x_coords[0]
    grid_east_outer_edge = x_coords[-1]
    grid_south_outer_edge = y_coords[0]
    grid_north_outer_edge = y_coords[-1]

    pixel_width = (grid_east_outer_edge - grid_west_outer_edge) / num_cols if num_cols > 0 else 0.0
    pixel_height = (grid_north_outer_edge - grid_south_outer_edge) / num_rows if num_rows > 0 else 0.0
    
    transform_origin_west = grid_west_outer_edge
    transform_origin_north = grid_north_outer_edge

    transform = from_origin(
        west=transform_origin_west,
        north=transform_origin_north,
        xsize=pixel_width,
        ysize=pixel_height
    )
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=num_rows,
        width=num_cols,
        count=1,
        dtype=str(data.dtype),
        crs=CRS.from_epsg(31287),
        transform=transform,
        nodata=np.nan
    ) as dst:
        data_to_write = np.flipud(data)
        dst.write(data_to_write, 1)
        dst.set_band_description(1, variable_name)
    
    print(f"Saved: {output_path}")
    try:
        with rasterio.open(output_path) as created_file:
            actual_bounds = created_file.bounds
            print(f"GeoTIFF bounds (west, south, east, north): {actual_bounds}")
            if created_file.crs:
                print(f"GeoTIFF CRS: {created_file.crs.to_string()}")
    except Exception as e:
        print(f"Could not verify bounds of saved GeoTIFF: {e}")

def safe_open_dataset(file_path):
    """Safely open a NetCDF dataset with chunking"""
    try:
        # Try opening with explicit chunking first
        chunks = {'time': 100}  # Process 100 time steps at once
        return xr.open_dataset(file_path, chunks=chunks)
    except Exception as e1:
        print(f"Chunked open failed: {str(e1)}")
        try:
            # Try with automatic chunking
            return xr.open_dataset(file_path, chunks='auto')
        except Exception as e2:
            print(f"Auto-chunked open failed: {str(e2)}")
            try:
                # Last resort: try without chunking but with limited cache
                return xr.open_dataset(file_path, cache=False)
            except Exception as e3:
                print(f"Standard open failed: {str(e3)}")
                raise

def get_year_month_combinations(start_year, end_year):
    """Generate a list of year-month combinations from start_year to end_year."""
    current_year = datetime.now().year
    end_year = min(end_year, current_year)
    months = [f"{m:02d}" for m in range(1, 13)]  # All months 01-12
    combinations = []
    
    for year in range(start_year, end_year + 1):
        # For the current year, only include months up to the current month
        if year == current_year:
            for month in months:
                if int(month) <= datetime.now().month:
                    combinations.append(f"{year}{month}")
        else:
            for month in months:
                combinations.append(f"{year}{month}")
    
    return combinations

def process_temperature_data(base_path, output_dir, start_year, end_year):
    """Process temperature (T2M) data and compute average and median values for each pixel."""
    output_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file_avg = os.path.join(output_dir, f'T2M_avg_{start_year}_{end_year}_all.tif')
    output_file_med = os.path.join(output_dir, f'T2M_med_{start_year}_{end_year}_all.tif')
    
    year_month_combinations = get_year_month_combinations(start_year, end_year)
    total_combinations = len(year_month_combinations)
    
    # Initialize running statistics
    sum_temp = None
    count_temp = None
    all_temps_for_median = []  # We'll need to store all values for median
    x_coords = None
    y_coords = None
    x_coords_for_geotiff = None
    y_coords_for_geotiff = None
    
    print("\nProcessing temperature data...")
    print(f"Total months to process: {total_combinations}")
    
    # Initialize progress tracking
    total_processed = 0
    total_time_points = 0
    
    # Create progress bar for months
    pbar_months = tqdm(year_month_combinations, desc="Processing months", unit="month")
    
    for ym_str in pbar_months:
        year = ym_str[:4]
        month = ym_str[4:]
        pbar_months.set_description(f"Processing {year}-{month}")
        
        t2m_file = os.path.join(base_path, "T2M", f"INCAL_HOURLY_T2M_{ym_str}.nc")
        
        if not os.path.exists(t2m_file):
            pbar_months.write(f"Temperature data file not found for {year}-{month}")
            continue
        
        try:
            with safe_open_dataset(t2m_file) as t2m_ds:
                if x_coords is None:
                    x_coords = t2m_ds.x.values
                    y_coords = t2m_ds.y.values
                    pbar_months.write(f"Grid dimensions: {len(x_coords)}x{len(y_coords)}")
                    pbar_months.write(f"X range: {x_coords[0]} to {x_coords[-1]}")
                    pbar_months.write(f"Y range: {y_coords[0]} to {y_coords[-1]}")

                    grid_mapping_var_name = None
                    for dv_name in t2m_ds.data_vars:
                        if 'grid_mapping' in t2m_ds[dv_name].attrs:
                            grid_mapping_var_name = t2m_ds[dv_name].attrs['grid_mapping']
                            if grid_mapping_var_name in t2m_ds:
                                break

                    temp_extents = {}
                    found_extents_from_attrs = False
                    if grid_mapping_var_name and grid_mapping_var_name in t2m_ds:
                        gm_var = t2m_ds[grid_mapping_var_name]
                        attr_map = {
                            'westernmost_easting': 'Westernmost_Easting',
                            'easternmost_easting': 'Easternmost_Easting',
                            'southernmost_northing': 'Southernmost_Northing',
                            'northernmost_northing': 'Northernmost_Northing'
                        }
                        all_attrs_present = True
                        for key, attr_name in attr_map.items():
                            if attr_name in gm_var.attrs:
                                try:
                                    temp_extents[key] = float(gm_var.attrs[attr_name])
                                except ValueError:
                                    all_attrs_present = False
                                    break
                            else:
                                all_attrs_present = False
                                break
                        
                        if all_attrs_present:
                            x_coords_for_geotiff = [temp_extents['westernmost_easting'], temp_extents['easternmost_easting']]
                            y_coords_for_geotiff = [temp_extents['southernmost_northing'], temp_extents['northernmost_northing']]
                            found_extents_from_attrs = True

                    if not found_extents_from_attrs:
                        x_res = (x_coords[1] - x_coords[0]) if len(x_coords) > 1 else 0.0
                        y_res = (y_coords[1] - y_coords[0]) if len(y_coords) > 1 else 0.0
                        
                        grid_west_outer_edge = x_coords[0] - x_res / 2
                        grid_east_outer_edge = x_coords[-1] + x_res / 2
                        grid_south_outer_edge = y_coords[0] - y_res / 2
                        grid_north_outer_edge = y_coords[-1] + y_res / 2
                        
                        x_coords_for_geotiff = [grid_west_outer_edge, grid_east_outer_edge]
                        y_coords_for_geotiff = [grid_south_outer_edge, grid_north_outer_edge]
                
                # Process all time points
                times = pd.to_datetime(t2m_ds.time.values)
                
                # Process in chunks to manage memory
                chunk_size = 100  # Process 100 time points at a time
                for i in range(0, len(times), chunk_size):
                    chunk_times = times[i:i + chunk_size]
                    chunk_temps = []
                    
                    try:
                        # Create progress bar for time points in this chunk
                        pbar_times = tqdm(chunk_times, desc=f"Time points {year}-{month} chunk {i//chunk_size + 1}", unit="point", leave=False)
                        for ts in pbar_times:
                            t2m_data = t2m_ds.sel(time=ts)["T2M"].values
                            chunk_temps.append(t2m_data)
                            total_time_points += 1
                            pbar_times.set_description(f"Processing {ts.strftime('%Y-%m-%d %H:%M')}")
                        
                        # Process chunk for average
                        chunk_array = np.stack(chunk_temps)
                        chunk_sum = np.nansum(chunk_array, axis=0)
                        chunk_count = np.sum(~np.isnan(chunk_array), axis=0)
                        
                        # Update running sum and count
                        if sum_temp is None:
                            sum_temp = chunk_sum
                            count_temp = chunk_count
                        else:
                            sum_temp += chunk_sum
                            count_temp += chunk_count
                        
                        # Store data for median calculation
                        all_temps_for_median.append(chunk_array)
                        
                        # Clear chunk data
                        del chunk_temps
                        del chunk_array
                        gc.collect()
                        
                    except Exception as te:
                        pbar_months.write(f"Error extracting data: {str(te)}")
                
                total_processed += 1
            
            # Force garbage collection after each month
            gc.collect()
            
        except Exception as e:
            pbar_months.write(f"Error processing temperature data for {year}-{month}")
            pbar_months.write(f"Error details: {str(e)}")
            continue
    
    pbar_months.close()
    print(f"\nSuccessfully processed {total_processed} out of {total_combinations} months")
    print(f"Total time points processed: {total_time_points}")
    
    if sum_temp is not None and count_temp is not None:
        print("\nComputing average and median temperatures...")
        
        # Compute average
        avg_temp = sum_temp / count_temp
        print("Average temperature computed")
        
        # Compute median (this will use more memory temporarily)
        print("Computing median (this may take a while)...")
        all_temps_array = np.concatenate(all_temps_for_median, axis=0)
        med_temp = np.nanmedian(all_temps_array, axis=0)
        print("Median temperature computed")
        
        print("\nSaving results...")
        # Save average temperature
        save_as_geotiff(
            avg_temp,
            x_coords_for_geotiff,
            y_coords_for_geotiff,
            output_file_avg,
            "Average Temperature (°C)"
        )
        
        # Save median temperature
        save_as_geotiff(
            med_temp,
            x_coords_for_geotiff,
            y_coords_for_geotiff,
            output_file_med,
            "Median Temperature (°C)"
        )
        
        # Clear large arrays
        del all_temps_array
        gc.collect()
    else:
        print("\nNo temperature data was processed")

def main():
    # Raw data paths
    base_path = "/Volumes/Expansion/Austria/PET/raw"
    output_dir = os.path.join(os.getcwd(), 'data')
    
    start_year = 2015
    end_year = 2024
    
    process_temperature_data(base_path, output_dir, start_year, end_year)
    
    print(f"\nExtraction complete. Temperature data saved to: {output_dir}")

if __name__ == "__main__":
    main() 