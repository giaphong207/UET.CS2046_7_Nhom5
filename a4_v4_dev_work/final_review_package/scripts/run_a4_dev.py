"""A4 V4 DEV-only CLI; authorization is separate from official FINAL release."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'src'))
from diabetes_research.dev_v4 import main
if __name__ == '__main__':
    main()
