"""
Set config parameters
"""

# Values to crop the images to ROI for measurement
x_crop = [450, 1450]    # [x_min, x_max] - Crop
y_crop = [350, 1050]    # [y_min, y_max] - Crop

# Reference Points: Rescale Depth Map
pt1 = (905, 545)        # (y, x) - R1
pt2 = (417, 1298)       # (y, x) - R2

# NEURAL PLUS
# depth_pt1 = 0.6967683    # in m
# depth_pt2 = 0.9677254    # in m

# ULTRA
depth_pt1 = 0.6978886    # in m
depth_pt2 = 0.9678357    # in m