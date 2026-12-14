"""Dashboard HTML templates."""
from pathlib import Path

def get_dashboard_template() -> str:
    """Load and return the raw HTML template string for the 3D dashboard."""
    template_path = Path(__file__).parent / "dashboard_3d_template.html"
    return template_path.read_text(encoding="utf-8")
