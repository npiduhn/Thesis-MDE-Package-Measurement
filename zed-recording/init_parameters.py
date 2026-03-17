import pyzed.sl as sl

# Create a InitParams
init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD1080            # HD720 & 60 fps recommended for spatial mapping
init_params.camera_fps = 30                                     # Frames per Second
init_params.coordinate_units = sl.UNIT.METER                    # centimeter, millimeter, feet, inches also possible (Default: MILLIMETER)
init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS              # Set depth mode. Options are: ULTRA, QUALITY, PERFORMANCE, NEURAL, NEURAL_PLUS
init_params.depth_minimum_distance = 0.3                        # Set minimum depth perception distance (Standard: 0,3 m)   !!! effects performance if too low
init_params.depth_maximum_distance = 3                          # Set maximum depth perception distance (Standard 20m (3D) & 40m (2D))
# init_params.depth_stabilization = True 	                    # Standard: True, for fixed cameras (fixed position)
init_params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE      # IMAGE: z - aus Kamera heraus, x - links nach rechts, y - oben nach unten
init_params.camera_image_flip = sl.FLIP_MODE.AUTO               # Dreht das Bild automatisch, wenn Kamera auf dem Kopf hängt