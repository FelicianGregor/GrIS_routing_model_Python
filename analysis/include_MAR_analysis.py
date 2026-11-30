# This is a script to analyse changes introduced from adding MAR instead of PDD

# IMPORTANT: RUN main model script beforehand so that melt_flat and daily _melt_inc_days are defined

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