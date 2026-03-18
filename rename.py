import os

root_dir = "/Users/adityakanojiya/Documents/Project"
exclude_dirs = {".git", ".venv", "__pycache__", "data", "models", "logs", "exports", "alphaedge.egg-info", "stocklab.egg-info"}
exclude_extensions = {".png", ".jpg", ".jpeg", ".db", ".csv", ".parquet", ".zip", ".tar.gz"}

def rename_content():
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs]
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            if ext in exclude_extensions or f == "rename.py":
                continue
            
            filepath = os.path.join(dirpath, f)
            with open(filepath, 'r', encoding='utf-8') as file:
                try:
                    content = file.read()
                except UnicodeDecodeError:
                    continue
            
            new_content = content.replace("AlphaEdge", "Stocklab").replace("alphaedge", "stocklab")
            
            if new_content != content:
                with open(filepath, 'w', encoding='utf-8') as file:
                    file.write(new_content)
                print(f"Updated content in: {filepath}")

def rename_dirs():
    # Rename alphaedge -> stocklab
    old_dir = os.path.join(root_dir, "alphaedge")
    new_dir = os.path.join(root_dir, "stocklab")
    if os.path.exists(old_dir):
        os.rename(old_dir, new_dir)
        print(f"Renamed directory {old_dir} to {new_dir}")
        
    # Remove old egg-info if it exists
    old_egg = os.path.join(root_dir, "alphaedge.egg-info")
    if os.path.exists(old_egg):
        import shutil
        shutil.rmtree(old_egg)
        print(f"Removed old egg-info: {old_egg}")

if __name__ == "__main__":
    print("Starting content replacement...")
    rename_content()
    print("Starting directory rename...")
    rename_dirs()
    print("Done!")
