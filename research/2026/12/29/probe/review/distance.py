"""Disable only utility-guided selection. Keep the pilot and diversity fallback."""
from pathlib import Path
file=Path(__file__).with_name('feedback.py')
source=file.read_text().replace('if not code or step%4==0:', 'if True:').replace('feedback.json','distance.json')
exec(compile(source,str(file),'exec'))
