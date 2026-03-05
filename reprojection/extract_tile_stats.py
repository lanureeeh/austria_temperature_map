import rasterio
import json
import numpy as np
from pathlib import Path
import sys

def parse_color_ramp(color_ramp_file):
    """Parse QGIS color ramp file and return color mapping"""
    colors = []
    with open(color_ramp_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or line.startswith('INTERPOLATION'):
                continue
            if line:
                parts = line.split(',')
                if len(parts) >= 5:
                    value = float(parts[0])
                    r, g, b, a = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                    colors.append((value, r, g, b, a))
    return sorted(colors, key=lambda x: x[0])

def get_color_for_value(value, color_ramp):
    """Get RGB color for a temperature value using linear interpolation"""
    if not color_ramp:
        return [128, 128, 128, 255]  # Default gray
    
    # If value is outside range, use closest color
    if value <= color_ramp[0][0]:
        return list(color_ramp[0][1:5])
    if value >= color_ramp[-1][0]:
        return list(color_ramp[-1][1:5])
    
    # Find the two colors to interpolate between
    for i in range(len(color_ramp) - 1):
        val1, r1, g1, b1, a1 = color_ramp[i]
        val2, r2, g2, b2, a2 = color_ramp[i + 1]
        
        if val1 <= value <= val2:
            # Linear interpolation
            if val2 == val1:
                return [r1, g1, b1, a1]
            
            ratio = (value - val1) / (val2 - val1)
            r = int(r1 + (r2 - r1) * ratio)
            g = int(g1 + (g2 - g1) * ratio)
            b = int(b1 + (b2 - b1) * ratio)
            a = int(a1 + (a2 - a1) * ratio)
            return [r, g, b, a]
    
    return [128, 128, 128, 255]  # Default gray

def mercator_tile_bounds(x, y, z):
    """Get the bounds of an XYZ tile in EPSG:3857 (Web Mercator)"""
    tile_size = 256
    initial_resolution = 2 * np.pi * 6378137 / tile_size
    origin_shift = 2 * np.pi * 6378137 / 2.0
    res = initial_resolution / (2 ** z)
    minx = x * tile_size * res - origin_shift
    maxx = (x + 1) * tile_size * res - origin_shift
    maxy = origin_shift - y * tile_size * res
    miny = origin_shift - (y + 1) * tile_size * res
    return minx, miny, maxx, maxy

def mercator_to_tile(x, y, z):
    """Convert Mercator coordinates to tile indices"""
    tile_size = 256
    initial_resolution = 2 * np.pi * 6378137 / tile_size
    origin_shift = 2 * np.pi * 6378137 / 2.0
    res = initial_resolution / (2 ** z)
    tx = int((x + origin_shift) / (tile_size * res))
    ty = int((origin_shift - y) / (tile_size * res))
    return tx, ty

def process_tiff(input_file, output_prefix, color_ramp_file, z_start=7, z_end=13):
    """Process a GeoTIFF file and generate tile statistics with colors"""
    print(f"Processing file: {input_file}")
    print(f"Using color ramp: {color_ramp_file}")
    
    # Parse color ramp
    color_ramp = parse_color_ramp(color_ramp_file)
    print(f"Loaded {len(color_ramp)} color stops")
    
    try:
        with rasterio.open(input_file) as src:
            bounds = src.bounds
            print(f"Dataset bounds: {bounds}")

            for z_level in range(z_start, z_end + 1):
                print(f"\nProcessing zoom level {z_level}")
                min_tx, max_ty = mercator_to_tile(bounds.left, bounds.top, z_level)
                max_tx, min_ty = mercator_to_tile(bounds.right, bounds.bottom, z_level)
                x_start, x_end = sorted([min_tx, max_tx])
                y_start, y_end = sorted([min_ty, max_ty])
                print(f"Tile range: x({x_start} to {x_end}), y({y_start} to {y_end})")
                
                tile_stats = {}
                
                for x in range(x_start, x_end + 1):
                    for y in range(y_start, y_end + 1):
                        tile_bounds = mercator_tile_bounds(x, y, z_level)
                        
                        try:
                            window = src.window(*tile_bounds)
                            data = src.read(1, window=window, boundless=True, fill_value=src.nodata)
                            
                            if data.size == 0:
                                continue
                            
                            valid_data = data[~np.isnan(data)] if np.isnan(src.nodata) else data[data != src.nodata]
                            
                            if valid_data.size > 0:
                                min_val = float(np.min(valid_data))
                                max_val = float(np.max(valid_data))
                                
                                # Get colors for min and max values
                                min_color = get_color_for_value(min_val, color_ramp)
                                max_color = get_color_for_value(max_val, color_ramp)
                                
                                tile_key = f"{z_level}/{x}/{y}"
                                tile_stats[tile_key] = {
                                    "min": min_val,
                                    "max": max_val,
                                    "min_color": min_color,
                                    "max_color": max_color
                                }
                        except Exception as e:
                            print(f"Error processing tile {z_level}/{x}/{y}: {str(e)}")
                            continue
                
                output_file = f"{output_prefix}_z{z_level}.json"
                print(f"Processed {len(tile_stats)} tiles with valid data at zoom {z_level}")
                with open(output_file, 'w') as f:
                    json.dump(tile_stats, f, indent=2)
                print(f"Saved results to {output_file}")

    except Exception as e:
        print(f"Error processing file: {str(e)}", file=sys.stderr)
        raise

def main():
    base_dir = Path("/Users/lnt/Desktop/KHoch3/Projects/Austria_1/Temperature_max_min_avg_med/reprojection")
    
    max_temp_input = base_dir / "max_temp_austria_clipped.tif"
    max_temp_output_prefix = base_dir / "tile_stats_max_temp"
    max_temp_color_ramp = base_dir / "max_temp_color_ramp.txt"
    process_tiff(str(max_temp_input), str(max_temp_output_prefix), str(max_temp_color_ramp), z_start=7, z_end=13)
    
    min_temp_input = base_dir / "min_temp_austria_clipped.tif"
    min_temp_output_prefix = base_dir / "tile_stats_min_temp"
    min_temp_color_ramp = base_dir / "min_temp_color_ramp.txt"
    process_tiff(str(min_temp_input), str(min_temp_output_prefix), str(min_temp_color_ramp), z_start=7, z_end=13)

if __name__ == "__main__":
    main() 