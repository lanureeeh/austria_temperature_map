import os
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
import pandas as pd
from datetime import datetime
import gc
import psutil
import sys

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / 1024 / 1024
    return f"{mem:.1f} MB"

def safe_open_dataset(file_path):
    """Safely open a NetCDF dataset with chunking"""
    print(f"Opening file: {file_path}")
    print(f"Current memory usage: {get_memory_usage()}")
    
    try:
        # Use smaller chunks for time dimension
        chunks = {'time': 6}  # Process 6 hours at a time
        print("Attempting to open with small chunks...")
        return xr.open_dataset(file_path, chunks=chunks)
    except Exception as e1:
        print(f"Small chunk open failed: {str(e1)}")
        try:
            print("Attempting auto-chunking...")
            return xr.open_dataset(file_path, chunks='auto')
        except Exception as e2:
            print(f"Auto-chunking failed: {str(e2)}")
            try:
                print("Attempting to open without chunking...")
                return xr.open_dataset(file_path, cache=False)
            except Exception as e3:
                print(f"All open attempts failed: {str(e3)}")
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

def initialize_output_files(output_file_avg, output_file_med, shape, x_coords, y_coords):
    """Initialize output GeoTIFF files"""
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
    
    # Create output files
    for output_file, description in [(output_file_avg, "T2M_average"), (output_file_med, "T2M_median")]:
        with rasterio.open(
            output_file,
            'w',
            driver='GTiff',
            height=num_rows,
            width=num_cols,
            count=1,
            dtype='float32',
            crs=CRS.from_epsg(31287),
            transform=transform,
            nodata=np.nan
        ) as dst:
            # Initialize with NaN
            dst.write(np.full((num_rows, num_cols), np.nan, dtype='float32'), 1)
            dst.set_band_description(1, description)
    
    return transform

def process_chunk(data_chunk, chunk_coords, output_file_avg, output_file_med, transform):
    """Process a chunk of data and write results directly to files"""
    rows, cols = chunk_coords
    
    try:
        # Calculate statistics for the chunk
        chunk_sum = np.nansum(data_chunk, axis=0)
        chunk_count = np.sum(~np.isnan(data_chunk), axis=0)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            chunk_avg = np.where(chunk_count > 0, chunk_sum / chunk_count, np.nan)
        
        # Calculate median for non-nan values
        chunk_med = np.full(data_chunk.shape[1:], np.nan)
        for i in range(len(rows)):
            for j in range(len(cols)):
                values = data_chunk[:, i, j][~np.isnan(data_chunk[:, i, j])]
                if len(values) > 0:
                    chunk_med[i, j] = np.median(values)
                del values
            gc.collect()
        
        # Update the output files
        with rasterio.open(output_file_avg, 'r+') as dst:
            window = rasterio.windows.Window(cols[0], rows[0], len(cols), len(rows))
            current_data = dst.read(1, window=window)
            valid_mask = ~np.isnan(chunk_avg)
            current_data[valid_mask] = chunk_avg[valid_mask]
            dst.write(current_data, 1, window=window)
            del current_data, valid_mask
            gc.collect()
        
        with rasterio.open(output_file_med, 'r+') as dst:
            window = rasterio.windows.Window(cols[0], rows[0], len(cols), len(rows))
            current_data = dst.read(1, window=window)
            valid_mask = ~np.isnan(chunk_med)
            current_data[valid_mask] = chunk_med[valid_mask]
            dst.write(current_data, 1, window=window)
            del current_data, valid_mask
            gc.collect()
    
    finally:
        # Clean up all variables
        del chunk_sum, chunk_count, chunk_avg, chunk_med
        gc.collect()

def process_temperature_data(base_path, output_dir, start_year, end_year):
    """Process temperature data and compute average and median values"""
    print(f"\nStarting temperature processing...")
    print(f"Initial memory usage: {get_memory_usage()}")
    
    output_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file_avg = os.path.join(output_dir, f'T2M_avg_{start_year}_{end_year}_all.tif')
    output_file_med = os.path.join(output_dir, f'T2M_med_{start_year}_{end_year}_all.tif')
    
    year_month_combinations = get_year_month_combinations(start_year, end_year)
    total_combinations = len(year_month_combinations)
    print(f"Total months to process: {total_combinations}")
    
    transform = None
    chunk_size = 25  # Reduced chunk size to 25x25 pixels
    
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
                        transform = initialize_output_files(output_file_avg, output_file_med, shape, x_coords, y_coords)
                        del x_coords, y_coords
                        gc.collect()
                    
                    # Process data in spatial chunks
                    for i in range(0, shape[0], chunk_size):
                        for j in range(0, shape[1], chunk_size):
                            rows = slice(i, min(i + chunk_size, shape[0]))
                            cols = slice(j, min(j + chunk_size, shape[1]))
                            
                            print(f"Processing chunk ({i}:{rows.stop}, {j}:{cols.stop})")
                            
                            try:
                                # Get all time points for this spatial chunk
                                # Process in time chunks to reduce memory usage
                                chunk_data = []
                                for t in range(0, len(t2m_ds.time), 6):
                                    t_end = min(t + 6, len(t2m_ds.time))
                                    time_chunk = t2m_ds["T2M"].isel(
                                        time=slice(t, t_end),
                                        y=rows,
                                        x=cols
                                    ).values
                                    chunk_data.append(time_chunk)
                                    del time_chunk
                                    gc.collect()
                                
                                # Stack time chunks
                                full_chunk = np.concatenate(chunk_data, axis=0)
                                del chunk_data
                                gc.collect()
                                
                                # Process the chunk
                                process_chunk(
                                    full_chunk,
                                    (range(rows.start, rows.stop), range(cols.start, cols.stop)),
                                    output_file_avg,
                                    output_file_med,
                                    transform
                                )
                                del full_chunk
                            finally:
                                gc.collect()
                                print(f"Memory usage after chunk: {get_memory_usage()}")
                
            except Exception as e:
                print(f"Error processing {year}-{month}: {str(e)}")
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