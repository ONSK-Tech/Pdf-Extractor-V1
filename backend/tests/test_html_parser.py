"""
Test suite for table_export.html_parser.
"""
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from table_export.html_parser import parse_html_tables

def test_merged_and_empty_cells():
    html_sample = """
    <table>
      <tr><th colspan="3">Employee Information</th></tr>
      <tr><th>Name</th><th>Age</th><th>Department</th></tr>
      <tr><td>Rahul</td><td>25</td><td rowspan="2">IT</td></tr>
      <tr><td>Priya</td><td></td></tr>
    </table>
    """
    tables = parse_html_tables(html_sample, default_title="Employees")
    assert len(tables) == 1, "Expected 1 table"
    t = tables[0]

    # Check merges
    print(f"[OK] Extracted {len(t.merges)} merge ranges:")
    for m in t.merges:
        print(f"     Merge: rows {m.start_row}..{m.end_row}, cols {m.start_col}..{m.end_col} -> '{m.value}'")

    assert len(t.merges) == 2, f"Expected 2 merges, got {len(t.merges)}"
    # First merge: row 1, cols 1..3
    assert t.merges[0].start_row == 1 and t.merges[0].end_row == 1
    assert t.merges[0].start_col == 1 and t.merges[0].end_col == 3
    # Second merge: rows 3..4, col 3
    assert t.merges[1].start_row == 3 and t.merges[1].end_row == 4
    assert t.merges[1].start_col == 3 and t.merges[1].end_col == 3

    # Check empty cell preservation (Priya's age at row 4, col 2 should be "")
    # Row 4 is index 3 in grid (1-based row 4)
    assert t.grid[3][0] == "Priya"
    assert t.grid[3][1] == ""  # Empty cell
    assert t.grid[3][2] == ""  # Covered by rowspan from row 3
    print("[OK] Empty cells and rowspan positions verified in grid.")
    print("     Grid snapshot:")
    for r in t.grid:
        print("     ", r)

def test_br_preserves_multiline_cell_text():
    html_sample = """
    <table>
      <tr><th>Hearing</th></tr>
      <tr><td>6/7/2000<br/>3 PM<br>Note</td></tr>
    </table>
    """
    t = parse_html_tables(html_sample)[0]
    assert t.grid[1][0] == "6/7/2000\n3 PM\nNote", repr(t.grid[1][0])
    print("[OK] <br/> newlines preserved verbatim inside table cells.")


def test_real_ppstructure_html():
    real_file = _BACKEND_DIR / "outputs" / "table_html" / "table_1_p01_r9.html"
    if real_file.exists():
        content = real_file.read_text(encoding="utf-8")
        tables = parse_html_tables(content, default_title="Real_Table")
        assert len(tables) == 1, "Expected 1 table in real output"
        print(f"[OK] Real PP-StructureV2 table parsed successfully:")
        print(tables[0].df)
    else:
        print("[SKIP] real file not found")

if __name__ == "__main__":
    test_merged_and_empty_cells()
    test_br_preserves_multiline_cell_text()
    test_real_ppstructure_html()
    print("\nALL STEP 2 TESTS PASSED!")
