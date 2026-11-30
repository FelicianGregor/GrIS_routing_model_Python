
# import modules
from rasterread import rasterread
import matplotlib.pyplot as plt
import rasterio
from rasterio.transform import from_origin
from rasterio.plot import show
import numpy as np
import contextily as ctx
import xarray as xr
import rioxarray
from pyproj import Transformer

# paths
ASC_path = "input_data/ice_thickness_LEV.asc"
TIF_path = "input_data/ice_thickness_LEV_UTM_22N.tif"   # NOTE: overwrites the old (half-cell shifted) file
MAR_path = r'C:\Users\Lenovo\Documents\St_Andrews\routing_model_clason\data_Kangerdlussuaq\RACMO_MAR_2009_ice_runoff\MARv3.14.3-10km-daily-ERA5-2009.nc'

# define one day first (for the plots)
DAY = 150

MAR_RES = 10000   # MAR cell resolution in m


####################
# 1) read the model DEM and build the CORRECT cell-centre coordinates
####################

# read the data (values only: NODATA -> NaN, grid = 95 x 175 model grid)
# X, Y from rasterread are NOT used for georeferencing: rasterread (like the MATLAB original)
# reads 'xllcenter' as if it were 'xllcorner' and adds half a cell -> X, Y are 250 m too far east/north.
# rasterread itself is left unchanged, because the model only uses grid indices.
dem, X, Y, _ = rasterread(ASC_path)

# read the 6 header lines ourselves to know whether the file gives cell centres or corners
header = {}
with open(ASC_path, "r") as f:
    for _ in range(6):
        key, value = f.readline().split()
        header[key.lower()] = float(value)
print("ASC header:", header)

res = header["cellsize"]          # 500 m
nrows, ncols = dem.shape          # 95, 175
assert (nrows, ncols) == (int(header["nrows"]), int(header["ncols"]))

# lower-left CELL CENTRE
if "xllcenter" in header:
    x_ll_centre = header["xllcenter"]
    y_ll_centre = header["yllcenter"]
else:   # xllcorner / yllcorner -> centre is half a cell further in
    x_ll_centre = header["xllcorner"] + res / 2
    y_ll_centre = header["yllcorner"] + res / 2

# cell-centre coordinates of the model grid (row 0 = north, as in rasterread / the model)
x_centres = x_ll_centre + np.arange(ncols) * res
y_centres = y_ll_centre + (nrows - 1 - np.arange(nrows)) * res

# check: how far are the rasterread coordinates off?
print("shift of rasterread X,Y vs. true centres (m):",
      X[0, 0] - x_centres[0], Y[0, 0] - y_centres[0])      # expected: 250, 250 with 'xllcenter'

# Construct affine transform from the true outer corner (upper left)
transform = from_origin(
    x_centres[0] - res / 2,
    y_centres[0] + res / 2,
    res,
    res)

# write output GeoTIFF
# NaN (from rasterread) is written as -9999, so the file has ONE nodata value only
dem_out = np.where(np.isnan(dem), -9999, dem).astype(np.float32)

with rasterio.open(
    TIF_path,
    "w",
    driver="GTiff",
    height=nrows,
    width=ncols,
    count=1,
    dtype="float32",
    crs="EPSG:32622",
    transform=transform,
    nodata=-9999
) as dst:

    dst.write(dem_out, 1)

# plot the raster with a basemap to check the position
with rasterio.open(TIF_path) as src:

    fig, ax = plt.subplots(figsize=(12, 10))

    img = show(src, ax=ax, cmap="viridis", alpha=0.7, zorder=2)

    ctx.add_basemap(ax, crs=src.crs, source=ctx.providers.Esri.WorldImagery, zorder=1)

    cbar = fig.colorbar(img.get_images()[0], ax=ax, shrink=0.75, pad=0.03)
    cbar.set_label("Ice thickness (m)", fontsize=12)

    ax.set_title("Ice thickness – Leverett Glacier (UTM 22N, cell centres corrected)")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")

    plt.show()


####################
# 2) DEM as xarray on the model grid (95 x 175) - no reprojection of the DEM anymore
####################

DEM_LEV = xr.DataArray(
    dem,
    dims=("y", "x"),
    coords={"y": y_centres, "x": x_centres},
    name="ice_thickness",
    attrs={"units": "m"})
DEM_LEV = DEM_LEV.rio.write_crs("EPSG:32622")

# glacier catchment = cells with data (non-NaN), exactly the model mask
catchment = DEM_LEV.notnull()
print("model grid:", DEM_LEV.shape, "| catchment cells:", int(catchment.sum()))


####################
# 3) load MAR melt (same as before)
####################

MAR = xr.open_dataset(MAR_path, decode_times=True)   # lazy loading

ME = MAR.ME                                      # extract the melt variable
ME_ATTRS = dict(ME.attrs)                        # take the units BEFORE .where (can drop attrs)
ME = ME.squeeze("SECTOR1_1", drop=True)          # drop the sector coordinate
ME = ME.transpose("TIME", "y", "x").load()
ME = ME.where(np.abs(ME) < 1e30)                 # remove MAR missing values
ME.attrs = ME_ATTRS                              # restore the melt attributes (units etc)
ME.attrs["cell_size"] = "10km"

# convert coordinates km -> m
ME = ME.assign_coords(
    x=ME.x * 1000,
    y=ME.y * 1000)

# set the CRS (EPSG:3413 as given in the MAR metadata)
ME = ME.rio.set_spatial_dims(x_dim="x", y_dim="y").rio.write_crs("EPSG:3413")


####################
# 4) nearest-neighbour sampling of MAR onto the 95 x 175 model grid
####################
# Instead of moving the DEM to EPSG:3413, every model cell centre (UTM 22N) is
# transformed to EPSG:3413 and the nearest MAR cell centre is looked up there.
# The MAR grid is regular in EPSG:3413, so the nearest centre in 2D is the
# nearest in x combined with the nearest in y.
# The model grid itself (shape, cell positions, outline) is not touched.

# all model cell centres as 2D arrays (95 x 175)
X_utm, Y_utm = np.meshgrid(x_centres, y_centres)

# transform the model cell centres UTM 22N -> EPSG:3413
utm_to_3413 = Transformer.from_crs("EPSG:32622", "EPSG:3413", always_xy=True)
X_3413, Y_3413 = utm_to_3413.transform(X_utm, Y_utm)

# tolerance: half a MAR cell (+1 m) -> an error instead of a silent snap to the edge
TOL = MAR_RES / 2 + 1.0

# index of the nearest MAR column / row for every model cell
ix = ME.indexes["x"].get_indexer(X_3413.ravel(), method="nearest", tolerance=TOL).reshape(X_3413.shape)
iy = ME.indexes["y"].get_indexer(Y_3413.ravel(), method="nearest", tolerance=TOL).reshape(Y_3413.shape)
if (ix < 0).any() or (iy < 0).any():
    raise ValueError(f"{(ix < 0).sum()} model cells have no MAR cell within {TOL} m")

# pick the MAR values: (TIME, 95, 175)
ME_LEV = xr.DataArray(
    ME.values[:, iy, ix],
    dims=("TIME", "y", "x"),
    coords={"TIME": ME.TIME, "y": y_centres, "x": x_centres},
    attrs=ME.attrs)
ME_LEV.attrs["cell_size"] = "500m (values: nearest MAR 10 km cell)"

# mask to the catchment (same mask as the model DEM)
ME_LEV = ME_LEV.where(catchment)
ME_LEV = ME_LEV.rio.write_crs("EPSG:32622")

print("MAR cells used in the catchment:",
      len(set(zip(iy[catchment.values], ix[catchment.values]))))

# check: values are unchanged MAR values (nearest neighbour creates no new values)
print("values identical to MAR:",
      np.allclose(np.where(catchment.values, ME.values[:, iy, ix], np.nan), ME_LEV.values, equal_nan=True))


####################
# 5) plot: native MAR (EPSG:3413) and MAR on the model grid (UTM 22N)
####################

date = str(ME.TIME.values[DAY])[:10]
units = ME.attrs.get("units", "")

# outline of the catchment in EPSG:3413 for the native plot (model cell centres transformed)
pad = 3 * MAR_RES
xmin, xmax = X_3413[catchment.values].min() - pad, X_3413[catchment.values].max() + pad
ymin, ymax = Y_3413[catchment.values].min() - pad, Y_3413[catchment.values].max() + pad

me_day_native = ME.isel(TIME=DAY).sel(x=slice(xmin, xmax), y=slice(ymin, ymax))  # MAR y is increasing
vmax = float(np.nanmax(me_day_native.values)) if np.isfinite(me_day_native.values).any() else 1.0

fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)

me_day_native.plot(ax=axes[0], cmap="Blues", vmin=0, vmax=vmax, cbar_kwargs={"label": f"ME ({units})"})
axes[0].contour(X_3413, Y_3413, catchment.values.astype(int), levels=[0.5], colors="k", linewidths=1.2)
axes[0].set_title(f"MAR ME, native 10 km (EPSG:3413) - {date}")
axes[0].set_xlabel("x EPSG:3413 (m)"); axes[0].set_ylabel("y EPSG:3413 (m)")

ME_LEV.isel(TIME=DAY).plot(ax=axes[1], cmap="Blues", vmin=0, vmax=vmax, cbar_kwargs={"label": f"ME ({units})"})
axes[1].contour(x_centres, y_centres, catchment.values.astype(int), levels=[0.5], colors="k", linewidths=1.2)
axes[1].set_title(f"MAR ME on model grid {nrows} x {ncols} (UTM 22N, 500 m)")
axes[1].set_xlabel("Easting (m)"); axes[1].set_ylabel("Northing (m)")

for ax in axes:
    ax.set_aspect("equal")
plt.show()


####################
# 6) numpy arrays for the model
####################

ME_LEV_np = ME_LEV.values                      # (TIME, 95, 175), NaN outside the catchment
assert ME_LEV_np.shape[1:] == dem.shape        # same grid as the model DEM
assert np.array_equal(np.isnan(ME_LEV_np[DAY]), np.isnan(dem))   # same outline as the model DEM

# take a subset => only the 99days from DOY 130 - DOY 228
ME_LEV_np = ME_LEV_np[130:229, :, :]

# flattened per day, in MATLAB column-major order like the model (A(:) -> ravel(order='F'))
#melt_flat[:, t] == ME_LEV_np[t].ravel(order='F')
n_time = ME_LEV_np.shape[0]
melt_flat = ME_LEV_np.transpose(1, 2, 0).reshape(nrows * ncols, n_time, order="F")
print("melt_flat:", melt_flat.shape, "(cells, days), units:", units)

# save to input_data folder
np.save('input_data/MAR_surface_melt_mmWE_day_DOY_130_228_2009.npy', melt_flat)


# compare MAR and PDD melting
from scipy.stats import linregress

x = melt_flat.flatten()
y = daily_melt_inc_days.flatten()

# corr and lin model for comparison
corr_r = np.corrcoef(melt_flat.flatten(), daily_melt_inc_days.flatten())[0, 1]
slope, intercept, _, _, _ = linregress(x, y)

# make the line
x_line = np.linspace(x.min(), x.max(), 200)
y_line = slope * x_line + intercept

# plot
plt.figure(figsize = (8, 8))
plt.scatter(x, y, alpha=0.15, s=5)
plt.plot(x_line, y_line, color = "red", label = f"y={slope:.3f}x + {intercept:.3f}")
plt.plot(x_line, x_line, "k--", label="1:1 line")
plt.xlabel("MAR surface melt [mmWE/day]")
plt.ylabel("PDD surface melt [mmWE/day]")
plt.title(f"Comparison (Pearson r = {corr_r:.3f})")
plt.legend()
plt.grid(alpha=0.2)
plt.axis("equal")
plt.tight_layout()
plt.show()
