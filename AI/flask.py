from flask import Flask
import sys
import os
import pandas as pd
import pickle as pkl
import subprocess
# Create the Flask application
app = Flask(__name__)


def run_script(script_name, args=None):
    """Run another Python script, optionally with arguments."""
    cmd = [sys.executable, script_name]
    if args:
        cmd += args
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] {script_name} failed!")
        sys.exit(result.returncode)
    print(f"[OK] Finished {script_name}")

# Another example route with a variable
@app.route("/api/predict")
def hello_name(name):
    run_script("main.py")
    run_script("mlb_ai.py")
    future_games = pd.read_csv('final_future_proccessing_data.csv')
    for entry in future_games:
        #READ TGHE PICKLE BEFORE THE PREDICT ON THAT ROW RETURN IT IN JSON FORMAT
    return f"Hello, {name}!"

# Run the app
if __name__ == "__main__":
    # debug=True enables live reload during development
    app.run(debug=True)

