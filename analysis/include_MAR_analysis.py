# This is a script to analyse changes introduced from adding MAR instead of PDD

# what I should be comparing
# - the input data in PDD vs MAR plot 
# - find out the source for MAR
# - compare results
#    - how much water routed to the bed, number of surface to bed connections
#    - 

# IMPORTANT: RUN main model script beforehand so that melt_flat and daily _melt_inc_days are defined
#import subprocess
#subprocess.run(["python", "Devel_SNOW_DELAY_FULL_MOULINS_AND_LAKES_MODEL_updated.py"])

# compare MAR and PDD melting
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
import pickle

#### load the results
with open("results/results_routing_model_MAR.pkl", "rb") as f:
    MAR_model = pickle.load(f)
with open("results/results_routing_model.pkl", "rb") as f:
    PDD_model = pickle.load(f)

# the full results from the gold standard results
PDD_model_full = np.load("tests/gold/gold_standard.npz")

x = np.mean(melt_flat, axis=0)
y = np.mean(PDD_model_full['daily_melt_inc_days'], axis = 0)

# corr and lin model for comparison
corr_r = np.corrcoef(x, y)[0, 1]
slope, intercept, _, _, _ = linregress(x, y)

# make the line
x_line = np.linspace(x.min(), x.max(), 200)
y_line = slope * x_line + intercept

from scipy.stats import linregress

# Bootstrap settings
n_bootstrap = 5000
rng = np.random.default_rng(42)

# Store bootstrap predictions
y_bootstrap = np.zeros((n_bootstrap, len(x_line)))

for i in range(n_bootstrap):

    # Resample paired observations with replacement
    idx = rng.choice(len(x), size=len(x), replace=True)

    x_boot = x[idx]
    y_boot = y[idx]

    # Fit regression
    slope_boot, intercept_boot, _, _, _ = linregress(x_boot, y_boot)

    # Predict
    y_bootstrap[i, :] = slope_boot * x_line + intercept_boot

# calculate 95% confidence interval
y_lower = np.percentile(y_bootstrap, 2.5, axis=0)
y_upper = np.percentile(y_bootstrap, 97.5, axis=0)

# plot
plt.figure(figsize = (5, 5))
plt.scatter(x, y, alpha=0.8, s=50)
plt.plot(x_line, y_line, color = "red", label = f"Melt_PDD={slope:.3f}MAR + {intercept:.3f}")
plt.plot(x_line, y_lower, "r--", color = "red", label = "95% CI")
plt.plot(x_line, y_upper, "r--", color = "red")
plt.plot(x_line, x_line, "k--", label="1:1 line")
plt.xlabel("MAR surface melt [mmWE/day]")
plt.ylabel("PDD surface melt [mmWE/day]")
plt.title(f"Pearsons r = {corr_r:.3f})")
plt.legend()
plt.grid(alpha=0.2)
plt.axis("equal")
plt.tight_layout()
plt.show()

print("MAR total number drained lakes: ", MAR_model["drained_lakes"].sum())
print("PDD total number drained lakes: ", PDD_model["drained_lakes"].sum())
print("MAR total number drained moulins: ", MAR_model["moulin_xyz"][:,2].sum())
print("PDD total number drained moulins: ", PDD_model["moulin_xyz"][:,2].sum())

percent_melt_to_bed # 96%
PDD_model_full["percent_melt_to_bed"] #75%

#MAR total number drained lakes:  1580.0
#PDD total number drained lakes:  708.0
#MAR total number drained moulins:  508.0
#PDD total number drained moulins:  328.0

xDOY = np.linspace(130, 228, 99)

plt.figure(figsize = (7, 4))
plt.plot(xDOY, np.mean(PDD_model_full['daily_melt_inc_days'], axis = 0), color = "darkblue", label = "PDD")
plt.plot(xDOY, np.mean(melt_flat, axis=0), color = "red", label = "MAR")
plt.xlabel("DOY")
plt.ylabel("melt [mmWE/day]")
plt.title("Mean catchment melt")
plt.grid()
plt.legend()
plt.show()


MAR_model.keys()


############ COORELATED INPUT:
x = melt_flat.flatten()
y = PDD_model_full['daily_melt_inc_days'].flatten()

# corr and lin model for comparison
corr_r = np.corrcoef(x, y)[0, 1]
slope, intercept, _, _, _ = linregress(x, y)

# make the line
x_line = np.linspace(x.min(), x.max(), 200)
y_line = slope * x_line + intercept

from scipy.stats import linregress

# Bootstrap settings
#n_bootstrap = 5000
#rng = np.random.default_rng(42)

# Store bootstrap predictions
#y_bootstrap = np.zeros((n_bootstrap, len(x_line)))

#for i in range(n_bootstrap):
#
#    # Resample paired observations with replacement
#    idx = rng.choice(len(x), size=len(x), replace=True)#
#
#    x_boot = x[idx]
##    y_boot = y[idx]
#
#    # Fit regression
#    slope_boot, intercept_boot, _, _, _ = linregress(x_boot, y_boot)#
#
#    # Predict
#    y_bootstrap[i, :] = slope_boot * x_line + intercept_boot

# calculate 95% confidence interval
#y_lower = np.percentile(y_bootstrap, 2.5, axis=0)
#y_upper = np.percentile(y_bootstrap, 97.5, axis=0)

# plot
plt.figure(figsize = (5, 5))
plt.scatter(x, y, alpha=0.8, s=50)
plt.plot(x_line, y_line, color = "red", label = f"Melt_PDD={slope:.3f}MAR + {intercept:.3f}")
#plt.plot(x_line, y_lower, "r--", color = "red", label = "95% CI")
#plt.plot(x_line, y_upper, "r--", color = "red")
plt.plot(x_line, x_line, "k--", label="1:1 line")
plt.xlabel("MAR surface melt [mmWE/day]")
plt.ylabel("PDD surface melt [mmWE/day]")
plt.title(f"Pearsons r = {corr_r:.3f})")
plt.legend()
plt.grid(alpha=0.2)
plt.axis("equal")
plt.tight_layout()
plt.show()
