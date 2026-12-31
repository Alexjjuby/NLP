# go to project folder
cd AlexAnders/NLP

# create virtual environment
python -m venv .venv 

# activate it
source .venv/bin/activate

echo -e "[INFO:] Installing necessary requirements..."

# install reqs
python3 -m pip install -r requirements.txt

# deactivate env 
deactivate

echo -e "[INFO:] Setup complete!"