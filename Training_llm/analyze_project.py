# filename: analyze_project.py (Corrected Version)

import os

# --- CONFIGURATION ---
# List the names of the key files you want me to see the content of.
# I've pre-filled this with the most important files from our project.
FILES_TO_READ = [
    'requirements.txt',
    '1_clean_and_prepare.py',
    '2_convert_to_jsonl.py',
    '3_fine_tune_dual_task_model.py',
    '4_evaluate_model.py',
    '5_dashboard.py',
    'model_inference.py',
    'verify_gpu_setup.py'
]

# The name of the output file this script will create.
OUTPUT_FILENAME = 'project_snapshot.txt'

# --- SCRIPT LOGIC ---

def get_directory_tree(start_path):
    """Generates a string representing the directory tree."""
    tree = []
    # Added 'results' to the ignore list to keep the output clean
    ignore_dirs = {'__pycache__', 'venv', '.git', '.vscode', 'results'}
    for root, dirs, files in os.walk(start_path):
        # Filter out ignored directories
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        level = root.replace(start_path, '').count(os.sep)
        indent = ' ' * 4 * level
        tree.append(f"{indent}{os.path.basename(root)}/")
        
        sub_indent = ' ' * 4 * (level + 1)
        for f in files:
            # Ignore the output file itself and pyc files
            if f != OUTPUT_FILENAME and not f.endswith('.pyc'):
                tree.append(f"{sub_indent}{f}")
    return '\n'.join(tree)

def read_file_content(filename):
    """Reads the content of a single file and returns it as a string."""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return f"--- File '{filename}' not found. ---"
    except Exception as e:
        return f"--- Error reading '{filename}': {e} ---"

# --- MAIN EXECUTION ---
def main():
    project_root = os.getcwd()
    
    with open(OUTPUT_FILENAME, 'w', encoding='utf-8') as outfile:
        print(f"Analyzing project in: {project_root}")
        print(f"Saving snapshot to: {OUTPUT_FILENAME}")
        
        # 1. Write the directory structure
        outfile.write("=" * 80 + "\n")
        # Corrected f-string (removed newline)
        outfile.write("### Project Directory Structure ###\n")
        outfile.write("=" * 80 + "\n")
        tree_structure = get_directory_tree(project_root)
        outfile.write(tree_structure + "\n\n")
        
        # 2. Write the content of key files
        for filename in FILES_TO_READ:
            outfile.write("=" * 80 + "\n")
            # Corrected f-string (removed newline)
            outfile.write(f"### Content of: {filename} ###\n")
            outfile.write("=" * 80 + "\n")
            content = read_file_content(filename)
            outfile.write(content + "\n\n")
            
    print("\n✅ Project snapshot created successfully!")
    print(f"Please copy the entire content of '{OUTPUT_FILENAME}' and share it.")

if __name__ == '__main__':
    main()