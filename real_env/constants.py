


# table_top_box = [
#     [0., 0.55], # minx, maxx
#     [-0.3, 0.3], # miny, maxy
#     [0.132, 0.45] # minz, maxz
# ]
    
table_top_box = [
    [0.1, 0.55], # minx, maxx
    [-0.3, 0.3], # miny, maxy # only see left hand 0.4
    [0.015, 0.6] # minz, maxz [0.01, 0.6]
]

scene_box = [
    [0.15, 0.6], # minx, maxx
    [-0.5, 0.5], # miny, maxy
    [0.0, None] # minz, maxz 0.187, None
]

n_obs_steps = 4
points_num = 512
depth_rescale = 2 # rescale to 1/3
