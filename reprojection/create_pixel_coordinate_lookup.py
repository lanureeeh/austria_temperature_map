import rasterio
import json
import numpy as np
from pathlib import Path
import sys

def create_pixel_temperature_lookup(min_temp_file, max_temp_file, output_file):
    """Create a coordinate-based lookup for exact temperature values at each pixel"""
    print(f"Creating pixel-level temperature lookup...")
    print(f"  Min temperature file: {min_temp_file}")
    print(f"  Max temperature file: {max_temp_file}")
    print(f"  Output file: {output_file}")
    
    try:
        with rasterio.open(min_temp_file) as min_src, rasterio.open(max_temp_file) as max_src:
            # Verify both files have same dimensions and transform
            if min_src.shape != max_src.shape:
                raise ValueError("Min and max temperature files have different dimensions")
            if min_src.transform != max_src.transform:
                raise ValueError("Min and max temperature files have different coordinate transforms")
            
            print(f"File dimensions: {min_src.width} x {min_src.height} pixels")
            print(f"Coordinate system: {min_src.crs}")
            
            # Read both datasets
            min_data = min_src.read(1)
            max_data = max_src.read(1)
            
            # Create the pixel lookup dictionary
            pixel_lookup = {}
            valid_pixels = 0
            
            # Process each pixel
            for row in range(min_src.height):
                for col in range(min_src.width):
                    min_val = min_data[row, col]
                    max_val = max_data[row, col]
                    
                    # Check if both values are valid (not nodata)
                    min_valid = not (np.isnan(min_val) if np.isnan(min_src.nodata) else min_val == min_src.nodata)
                    max_valid = not (np.isnan(max_val) if np.isnan(max_src.nodata) else max_val == max_src.nodata)
                    
                    if min_valid and max_valid:
                        # Convert pixel coordinates to geographic coordinates (lat/lng)
                        x, y = min_src.xy(row, col)  # Get center coordinates of pixel
                        
                        # Convert from source CRS to WGS84 (lat/lng)
                        from rasterio.warp import transform
                        lng, lat = transform(min_src.crs, 'EPSG:4326', [x], [y])
                        
                        # Create coordinate key (rounded to avoid floating point precision issues)
                        coord_key = f"{lat[0]:.6f},{lng[0]:.6f}"
                        
                        pixel_lookup[coord_key] = {
                            "min_temp": float(min_val),
                            "max_temp": float(max_val),
                            "pixel_row": int(row),
                            "pixel_col": int(col)
                        }
                        valid_pixels += 1
                
                # Progress indicator
                if (row + 1) % 50 == 0:
                    print(f"  Processed {row + 1}/{min_src.height} rows... ({valid_pixels:,} valid pixels so far)")
            
            print(f"Total valid pixels processed: {valid_pixels:,}")
            
            # Create the final JSON structure
            result = {
                "metadata": {
                    "total_pixels": valid_pixels,
                    "file_dimensions": {
                        "width": min_src.width,
                        "height": min_src.height
                    },
                    "bounds": {
                        "left": min_src.bounds.left,
                        "bottom": min_src.bounds.bottom,
                        "right": min_src.bounds.right,
                        "top": min_src.bounds.top
                    },
                    "crs": str(min_src.crs),
                    "coordinate_precision": 6  # decimal places for lat/lng keys
                },
                "pixels": pixel_lookup
            }
            
            # Save the result
            print(f"Saving to {output_file}...")
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"✓ Pixel lookup file created successfully!")
            print(f"  File contains {valid_pixels:,} pixel locations")
            
            # Show some statistics
            temps_min = [p["min_temp"] for p in pixel_lookup.values()]
            temps_max = [p["max_temp"] for p in pixel_lookup.values()]
            
            print(f"Temperature ranges:")
            print(f"  Min temperatures: {min(temps_min):.2f}°C to {max(temps_min):.2f}°C")
            print(f"  Max temperatures: {min(temps_max):.2f}°C to {max(temps_max):.2f}°C")
            
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        raise

def create_optimized_lookup(input_file, output_file):
    """Create a more compact lookup optimized for web use"""
    print(f"Creating optimized lookup from {input_file}...")
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Create a more compact structure for web use
    optimized = {
        "total_pixels": data["metadata"]["total_pixels"],
        "temp_data": {}
    }
    
    for coord_key, pixel_data in data["pixels"].items():
        # More compact format - just the essential temperature data
        optimized["temp_data"][coord_key] = [
            round(pixel_data["min_temp"], 2),  # Round to 2 decimal places
            round(pixel_data["max_temp"], 2)
        ]
    
    with open(output_file, 'w') as f:
        json.dump(optimized, f, separators=(',', ':'))  # Compact JSON
    
    print(f"✓ Optimized lookup saved to {output_file}")
    
    # Show file sizes
    import os
    original_size = os.path.getsize(input_file) / 1024 / 1024  # MB
    optimized_size = os.path.getsize(output_file) / 1024 / 1024  # MB
    
    print(f"File sizes:")
    print(f"  Original: {original_size:.1f} MB")
    print(f"  Optimized: {optimized_size:.1f} MB")
    print(f"  Compression: {((original_size - optimized_size) / original_size * 100):.1f}%")

def main():
    base_dir = Path("/Users/lnt/Desktop/KHoch3/Projects/Austria_1/Temperature_max_min_avg_med/reprojection")
    
    min_temp_input = base_dir / "min_temp_austria_clipped.tif"
    max_temp_input = base_dir / "max_temp_austria_clipped.tif"
    
    # Create detailed pixel lookup
    detailed_output = base_dir / "pixel_temperature_lookup.json"
    create_pixel_temperature_lookup(str(min_temp_input), str(max_temp_input), str(detailed_output))
    
    # Create optimized version for web use
    optimized_output = base_dir / "pixel_temperature_lookup_optimized.json"
    create_optimized_lookup(str(detailed_output), str(optimized_output))
    
    print("\n" + "="*50)
    print("USAGE in JavaScript:")
    print("="*50)
    print("""
// Load the optimized lookup data
fetch('pixel_temperature_lookup_optimized.json')
  .then(response => response.json())
  .then(tempData => {
    
    map.on('click', function(e) {
      const lat = e.latlng.lat;
      const lng = e.latlng.lng;
      
      // Create coordinate key (same precision as in the data)
      const coordKey = `${lat.toFixed(6)},${lng.toFixed(6)}`;
      
      // Look up temperature data for this exact pixel
      const tempValues = tempData.temp_data[coordKey];
      
      if (tempValues) {
        const minTemp = tempValues[0];  // Min temperature
        const maxTemp = tempValues[1];  // Max temperature
        
        const popupContent = `
          <div style="font-family: sans-serif; line-height: 1.4;">
            <strong>Exact Pixel Temperature</strong><br>
            <span style="color: #313695;">Min Temperature:</span> ${minTemp}°C<br>
            <span style="color: #d73027;">Max Temperature:</span> ${maxTemp}°C<br>
            <small>Coordinates: ${lat.toFixed(6)}, ${lng.toFixed(6)}</small>
          </div>
        `;
        
        L.popup()
          .setLatLng(e.latlng)
          .setContent(popupContent)
          .openOn(map);
      } else {
        L.popup()
          .setLatLng(e.latlng)
          .setContent('<div>No temperature data for this location</div>')
          .openOn(map);
      }
    });
  });
""")

if __name__ == "__main__":
    main() 