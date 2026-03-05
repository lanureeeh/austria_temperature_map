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
        return xr.open_dataset(file_path)
    except Exception as e1:
        print(f"Standard open failed: {str(e1)}")
        try:
            chunks = {'time': 1}
            return xr.open_dataset(file_path, chunks=chunks)
        except Exception as e2:
            print(f"Chunked open failed: {str(e2)}")
            try:
                return xr.open_dataset(file_path, chunks='auto')
            except Exception as e3:
                print(f"Auto-chunked open failed: {str(e3)}")
                raise

def process_temperature_data_test(base_path, output_dir):
    """Process temperature (T2M) data for July 2024 only."""
    output_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file_avg = os.path.join(output_dir, 'T2M_avg_2024-07_test.tif')
    output_file_med = os.path.join(output_dir, 'T2M_med_2024-07_test.tif')
    
    all_temps = []
    x_coords = None
    y_coords = None
    x_coords_for_geotiff = None
    y_coords_for_geotiff = None
    
    print("\nProcessing temperature data for July 2024...")
    
    # Initialize progress tracking
    total_time_points = 0
    
    # Process only July 2024
    year = "2024"
    month = "07"
    ym_str = f"{year}{month}"
    
    t2m_file = os.path.join(base_path, "T2M", f"INCAL_HOURLY_T2M_{ym_str}.nc")
    
    if not os.path.exists(t2m_file):
        print(f"Temperature data file not found: {t2m_file}")
        return
    
    try:
        print(f"Opening file: {t2m_file}")
        with safe_open_dataset(t2m_file) as t2m_ds:
            print(f"Successfully opened file")
            print(f"Dataset size: {t2m_ds.nbytes / 1e9:.2f} GB")
            
            if x_coords is None:
                x_coords = t2m_ds.x.values
                y_coords = t2m_ds.y.values
                print(f"Grid dimensions: {len(x_coords)}x{len(y_coords)}")
                print(f"X range: {x_coords[0]} to {x_coords[-1]}")
                print(f"Y range: {y_coords[0]} to {y_coords[-1]}")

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
            
            # Process all time points for July 2024
            times = pd.to_datetime(t2m_ds.time.values)
            
            try:
                # Create progress bar for time points
                pbar_times = tqdm(times, desc="Processing time points", unit="point")
                for ts in pbar_times:
                    t2m_data = t2m_ds.sel(time=ts)["T2M"].values
                    all_temps.append(t2m_data)
                    total_time_points += 1
                    pbar_times.set_description(f"Processing {ts.strftime('%Y-%m-%d %H:%M')}")
            except Exception as te:
                print(f"Error extracting data: {str(te)}")
            
            print(f"\nTotal time points processed: {total_time_points}")
        
        gc.collect()
        
    except Exception as e:
        print(f"Error processing temperature data for {year}-{month}")
        print(f"Error details: {str(e)}")
        return
    
    if all_temps:
        print("\nComputing average and median temperatures...")
        with tqdm(total=2, desc="Computing statistics") as pbar:
            # Stack all temperature arrays
            all_temps_array = np.stack(all_temps)
            
            # Compute average
            avg_temp = np.nanmean(all_temps_array, axis=0)
            pbar.update(1)
            
            # Compute median
            med_temp = np.nanmedian(all_temps_array, axis=0)
            pbar.update(1)
            
        print(f"Computed temperature array shapes: {avg_temp.shape}")
        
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
    else:
        print("\nNo temperature data was processed")

def main():
    # Raw data paths
    base_path = "/Volumes/Expansion/Austria/PET/raw"
    output_dir = os.path.join(os.getcwd(), 'data')
    
    process_temperature_data_test(base_path, output_dir)
    
    print(f"\nTest extraction complete. Temperature data saved to: {output_dir}")

if __name__ == "__main__":
    main() 