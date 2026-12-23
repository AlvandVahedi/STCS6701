import sys
from pathlib import Path

# selection/ on the path, so both `import bayes.field` and `import reference_field` resolve
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
