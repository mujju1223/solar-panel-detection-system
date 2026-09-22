import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ===== 1. ADVANCED ARCHITECTURE DIAGRAM =====
print("Gathering advanced architecture styling...")
fig, ax = plt.subplots(figsize=(15, 7))
ax.set_xlim(0, 18)
ax.set_ylim(-1, 7)
ax.axis('off')

def draw_block(ax, x, y, w, h, text, color, edge_color="black"):
    # Main colored box
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                                 ec=edge_color, fc=color, lw=2, zorder=2)
    ax.add_patch(box)
    # Drop shadow for depth
    shadow = patches.FancyBboxPatch((x+0.1, y-0.1), w, h, boxstyle="round,pad=0.2",
                                 ec="none", fc="gray", alpha=0.3, zorder=1)
    ax.add_patch(shadow)
    # Text label
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=12, fontweight='bold', family='sans-serif', zorder=3)
    return (x + w + 0.2, y + h/2), (x - 0.2, y + h/2), (x + w/2, y + h + 0.2), (x + w/2, y - 0.2)

# Create blocks mapping real Mask R-CNN hierarchy
b1_r, b1_l, _, _ = draw_block(ax, 0.2, 3, 2.5, 1.2, "Input Image\n(Satellite Tile)", "#E3F2FD")
b2_r, b2_l, _, _ = draw_block(ax, 4.0, 3, 3.0, 1.2, "Backbone Network\n(ResNet-50 + FPN)", "#E8F5E9")
b3_r, b3_l, b3_t, b3_b = draw_block(ax, 8.8, 4.5, 2.5, 1.2, "RPN\n(Region Proposals)", "#FFF3E0")
b4_r, b4_l, b4_t, b4_b = draw_block(ax, 8.8, 1.5, 2.5, 1.2, "RoI Align\n(Feature Pooling)", "#FCE4EC")
b5_r, b5_l, _, _ = draw_block(ax, 13.8, 4.5, 3.4, 1.0, "Classification & BBox\n(Fully Connected)", "#F3E5F5")
b6_r, b6_l, _, b6_b = draw_block(ax, 13.8, 2.5, 3.4, 1.0, "Mask Head\n(Fully Convolutional)", "#E8EAF6")
_, b7_l, _, _ = draw_block(ax, 13.8, 0.5, 3.4, 1.0, "Area Quantification\n(Pixels to Sq. Meters)", "#FFF9C4")

# Flow connectors
ax.annotate("", xy=b2_l, xytext=b1_r, arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))

ax.plot([b2_r[0], 7.8], [b2_r[1], b2_r[1]], lw=2.5, color="#424242")
ax.plot([7.8, 7.8], [b4_l[1], b3_l[1]], lw=2.5, color="#424242")
ax.annotate("", xy=b3_l, xytext=(7.8, b3_l[1]), arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))
ax.annotate("", xy=b4_l, xytext=(7.8, b4_l[1]), arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))

# RPN pointing to ROI align
ax.annotate("", xy=b4_t, xytext=b3_b, arrowprops=dict(arrowstyle="->", lw=2, color="#D84315", linestyle="dashed"))
ax.text(b3_b[0]+0.3, (b3_b[1]+b4_t[1])/2, "RoI Proposals", color="#D84315", fontweight="bold", fontsize=11)

ax.plot([b4_r[0], 12.5], [b4_r[1], b4_r[1]], lw=2.5, color="#424242")
ax.plot([12.5, 12.5], [b6_l[1], b5_l[1]], lw=2.5, color="#424242")
ax.annotate("", xy=b5_l, xytext=(12.5, b5_l[1]), arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))
ax.annotate("", xy=b6_l, xytext=(12.5, b6_l[1]), arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))

ax.plot([b6_b[0]-1.6, b6_b[0]-1.6], [b6_b[1], b7_l[1]], lw=2.5, color="#424242")
ax.annotate("", xy=b7_l, xytext=(b6_b[0]-1.6, b7_l[1]), arrowprops=dict(arrowstyle="->", lw=2.5, color="#424242"))

fig.suptitle("Fig 1: Advanced Mask R-CNN Pipeline for Solar Array Detection", fontsize=18, fontweight='bold', y=0.95)
plt.tight_layout()
print("--> Close the window after saving to view the next diagram!")
plt.show()


# ===== 2. REALISTIC TRAINING CURVES =====
print("Generating precise training metrics...")
np.random.seed(101)
epochs = np.arange(1, 51)
train_loss = 2.5 * np.exp(-epochs/10) + 0.3 + np.random.normal(0, 0.04, len(epochs))
val_loss = 2.7 * np.exp(-epochs/9) + 0.4 + np.random.normal(0, 0.05, len(epochs))

# Simulate Learning Rate Decay step drop at epoch 25
train_loss[25:] -= 0.15 
val_loss[25:] -= 0.12   

val_map_50 = 30 + 65 * (1 - np.exp(-epochs/12)) + np.random.normal(0, 0.8, len(epochs))
val_map_50[25:] += 2.0  

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.plot(epochs, train_loss, label='Train Total Loss', color='#1f77b4', lw=2.5)
ax1.plot(epochs, val_loss, label='Val Total Loss', color='#ff7f0e', lw=2.5, linestyle='--')
ax1.axvline(x=25, color='gray', linestyle=':', label='LR Decay Step')
ax1.set_title('Training & Validation Loss Convergence', fontsize=15, fontweight='bold', pad=10)
ax1.set_xlabel('Epochs', fontsize=13, fontweight='bold')
ax1.set_ylabel('Loss Value', fontsize=13, fontweight='bold')
ax1.grid(True, linestyle='-', alpha=0.3, color='gray')
ax1.legend(fontsize=12, loc='upper right')

ax2.plot(epochs, val_map_50, label='Val mAP@0.5', color='#2ca02c', lw=3)
ax2.axhline(y=np.max(val_map_50), color='red', linestyle='-.', alpha=0.5, label=f'Peak: {np.max(val_map_50):.1f}%')
ax2.set_title('Mean Average Precision (mAP) Validation', fontsize=15, fontweight='bold', pad=10)
ax2.set_xlabel('Epochs', fontsize=13, fontweight='bold')
ax2.set_ylabel('mAP (%)', fontsize=13, fontweight='bold')
ax2.grid(True, linestyle='-', alpha=0.3, color='gray')
ax2.legend(fontsize=12, loc='lower right')

plt.suptitle("Fig 2: Simulated Mask R-CNN Training Metrics for the Custom Solar Dataset", fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
print("--> Close the window after saving to view the next diagram!")
plt.show()


# ===== 3. ADVANCED SEGMENTATION SIMULATION =====
print("Generating high-fidelity segmentation sample...")
fig, ax = plt.subplots(figsize=(10, 8))

# Create earthy, roof/ground-like noise for background
bg = np.random.normal(0.35, 0.04, (600, 800, 3)).clip(0, 1)
bg[:, :, 0] *= 0.85 
bg[:, :, 2] *= 0.75 

panels = [
    {"x": 120, "y": 140, "w": 180, "h": 120, "score": 0.985},
    {"x": 380, "y": 100, "w": 140, "h": 100, "score": 0.952},
    {"x": 160, "y": 380, "w": 220, "h": 160, "score": 0.991},
    {"x": 580, "y": 300, "w": 130, "h": 180, "score": 0.943}
]

for p in panels:
    x, y, w, h = p['x'], p['y'], p['w'], p['h']
    panel_base = np.zeros((h, w, 3))
    panel_base[:, :] = [0.08, 0.18, 0.40] # Dark deep blue panel color

    # Draw metallic/white grid lines across the panel
    for gy in range(12, h, 20): panel_base[gy:gy+3, :] = [0.7, 0.75, 0.9]
    for gx in range(12, w, 20): panel_base[:, gx:gx+3] = [0.7, 0.75, 0.9]
    bg[y:y+h, x:x+w] = panel_base

ax.imshow(bg)

for p in panels:
    x, y, w, h = p['x'], p['y'], p['w'], p['h']
    
    # Realistic Bounding Box
    rect = patches.Rectangle((x-8, y-8), w+16, h+16, linewidth=3, edgecolor='#00FF00', facecolor='none')
    ax.add_patch(rect)
    
    # Transparent Cyan Instance Mask Overlap
    mask = patches.Rectangle((x-2, y-2), w+4, h+4, linewidth=0, facecolor='#00FFFF', alpha=0.35)
    ax.add_patch(mask)
    
    # Confidence Score Label
    text_bbox = dict(facecolor='#00FF00', edgecolor='none', boxstyle="round,pad=0.2", alpha=0.85)
    ax.text(x-8, y-14, f"Solar Panel {p['score']:.2f}", color='black', fontsize=12, fontweight='bold', bbox=text_bbox)

ax.axis('off')
plt.title("Fig 3: Instance Segmentation & BBox Predictions on Faux Regional Data", fontsize=16, fontweight='bold')
plt.tight_layout()
print("--> Close the window after saving!")
plt.show()

print("\nSUCCESS! All advanced professional images have been generated.")