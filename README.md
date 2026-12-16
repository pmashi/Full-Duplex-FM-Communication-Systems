# Full-Duplex-FM-Communication-Systems
Design a FM full duplex radio for point-to-point communication between two stations located within SBU west and east campuses. Each station shall interface with your hardware using an integrated head set with a microphone and speaker. 

This project will utilize the AD9363 transreceiver for communication protocol. 

To run the Python code. 

```
python -m venv .venv
```

Activate (WINDOWS): 
```
.venv\Scripts\activate
```
macOS or Linux
```
source .venv/bin/activate
```

Install dependencies
``` 
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib soundfile
```

Run the Python code. 
You may either run the speech test alone, or the full suite including the speech test:
```
python simulations/test_duplex.py
python simulations/main.py > results.txt
```

Figures will generate in `figures/` and `result.txt` will generate in the root directory. 