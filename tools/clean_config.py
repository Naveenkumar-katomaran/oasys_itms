import json

INPUT_FILE = '/home/katomaran/project/ITMS/phase1/9apr (copy)/config copy.json'
KEEP_CAMS = ['c1', 'c2']

def filter_config(data):
    # 1. enabled_cameras
    if 'enabled_cameras' in data:
        data['enabled_cameras'] = [c for c in data['enabled_cameras'] if c in KEEP_CAMS]
    
    # 2. Iterate through all keys and filter dictionaries that are camera-indexed
    # We identify them if they have many current camera IDs or known camera patterns.
    for key, value in data.items():
        if isinstance(value, dict):
            # Check if this dict contains lots of camera keys (e.g. 'c3', 'c4', 'entry_camera')
            # If so, keep only KEEP_CAMS keys
            potential_cams = [k for k in value.keys() if k.startswith('c') or 'camera' in k]
            if len(potential_cams) > 2:
                new_dict = {}
                for k in KEEP_CAMS:
                    if k in value:
                        new_dict[k] = value[k]
                # Special cases like 'parent_folder' in camera_numberplate_path or 'all_camera'
                for k in ['parent_folder', 'all_camera']:
                    if k in value:
                        new_dict[k] = value[k]
                data[key] = new_dict
        
        # Hand-handle 'db' since it's nested
        if key == 'db' and isinstance(value, dict):
            if 'camera_id' in value:
                value['camera_id'] = {k: value['camera_id'][k] for k in KEEP_CAMS if k in value['camera_id']}

    return data

with open(INPUT_FILE, 'r') as f:
    config = json.load(f)

filtered = filter_config(config)

with open(INPUT_FILE, 'w') as f:
    json.dump(filtered, f, indent=2)

print("Config cleaned successfully.")
