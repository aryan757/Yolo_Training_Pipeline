import subprocess
import sys
import os

def run_script(script_path):
    """Run a Python script and handle errors."""
    try:
        print(f"Running {script_path}...")
        result = subprocess.run([sys.executable, script_path], 
                              check=True, 
                              capture_output=True, 
                              text=True)
        print(f"✓ {script_path} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error running {script_path}:")
        print(f"Exit code: {e.returncode}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    """Main pipeline function."""
    print("Starting YOLO Training Pipeline...")
    
    # Define the scripts to run in order
    scripts = [
        "prepare_dataset.py",
        "model_traning.py"
    ]
    
    # Run each script in sequence
    for script in scripts:
        if os.path.exists(script):
            success = run_script(script)
            if not success:
                print(f"Pipeline failed at {script}")
                sys.exit(1)
        else:
            print(f"Error: {script} not found in current directory")
            sys.exit(1)
    
    print("✓ Pipeline completed successfully!")

if __name__ == "__main__":
    main()

