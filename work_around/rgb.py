import numpy as np
import matplotlib.pyplot as plt

# --- Define RGB directions (unit vectors) ---P

# Intensity (luminance) direction: equal RGB
u_intensity = np.array([1, 1, 1])
u_intensity = u_intensity / np.linalg.norm(u_intensity)

# Specular direction: illumination color (slightly warm light)
u_specular = np.array([1.0, 0.95, 0.9])
u_specular = u_specular / np.linalg.norm(u_specular)

# Skin-tone (diffuse DC) direction
u_skin = np.array([0.78, 0.57, 0.44])
u_skin = u_skin / np.linalg.norm(u_skin)

# Pulse direction (stronger in green)
u_pulse = np.array([0.2, 1.0, 0.1])
u_pulse = u_pulse / np.linalg.norm(u_pulse)

# --- Plot setup ---
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

def plot_direction(u, label, color):
    ax.quiver(
        0, 0, 0,
        u[0], u[1], u[2],
        length=1.0,
        linewidth=3,
        color=color,
        arrow_length_ratio=0.1,
        label=label
    )

# Plot directions
plot_direction(u_intensity, "Intensity (luminance)", "black")
plot_direction(u_specular, "Specular (illumination)", "orange")
plot_direction(u_skin, "Skin-tone (diffuse DC)", "brown")
plot_direction(u_pulse, "Pulse (blood)", "green")

# --- Axes formatting ---
ax.set_xlabel("R")
ax.set_ylabel("G")
ax.set_zlabel("B")

ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.set_zlim([0, 1])

ax.set_title("RGB Space: Intensity, Specular, Skin, and Pulse Directions")
ax.legend()

plt.tight_layout()
plt.show()
