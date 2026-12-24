"""
Test suite for table_export.excel_exporter.
"""
import sys
from pathlib import Path
import openpyxl

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from table_export.html_parser import parse_html_tables
from table_export.table_merger import PageTable
from table_export.excel_exporter import export_tables_to_excel


def test_excel_export_workflow():
    # Table 1 with merged header and empty cell
    html_1 = """
    <table>
      <tr><th colspan="3">Department Summary</th></tr>
      <tr><th>Dept</th><th>Headcount</th><th>Budget</th></tr>
      <tr><td>Engineering</td><td>42</td><td>$500k</td></tr>
      <tr><td>Marketing</td><td></td><td>$200k</td></tr>
    </table>
    """

    # Table 2 simple table
    html_2 = """
    <table>
      <tr><th>Quarter</th><th>Revenue</th><th>Profit</th></tr>
      <tr><td>Q1</td><td>100000</td><td>25000</td></tr>
      <tr><td>Q2</td><td>125000</td><td>32000</td></tr>
    </table>
    """

    t1 = parse_html_tables(html_1, default_title="Summary")[0]
    t2 = parse_html_tables(html_2, default_title="Financials")[0]

    pt1 = PageTable(page_number=1, table=t1, region_id=1)
    pt2 = PageTable(page_number=2, table=t2, region_id=1)

    out_path = _BACKEND_DIR / "outputs" / "test_report.xlsx"
    saved_path = export_tables_to_excel([pt1, pt2], out_path)

    assert saved_path.exists(), f"File {saved_path} was not created"
    print(f"[OK] Excel created at: {saved_path}")

    # Inspect the created workbook with openpyxl
    wb = openpyxl.load_workbook(saved_path)
    sheet_names = wb.sheetnames
    print(f"[OK] Workbook sheet names: {sheet_names}")
    assert len(sheet_names) == 2, f"Expected 2 sheets, found {len(sheet_names)}"

    # Check sheet 1
    ws1 = wb[sheet_names[0]]
    # Check top-left cell value
    assert ws1["A1"].value == "Department Summary"
    # Check merge
    merge_ranges = [str(r) for r in ws1.merged_cells.ranges]
    print(f"[OK] Sheet 1 merged ranges: {merge_ranges}")
    assert "A1:C1" in merge_ranges, "Expected A1:C1 to be merged"

    # Check empty cell (Marketing headcount at B4)
    marketing_headcount = ws1["B4"].value
    print(f"[OK] Empty cell value at B4: '{marketing_headcount}'")
    assert marketing_headcount == "" or marketing_headcount is None

    # Check sheet 2 numeric values
    ws2 = wb[sheet_names[1]]
    assert ws2["A2"].value == "Q1"
    assert ws2["B2"].value == 100000, f"Expected numeric 100000, got {ws2['B2'].value}"

    # Verify '@' text-safe preservation for dates, fractions/survey IDs, leading zeros, trailing zeros & >15-digit IDs
    html_text_safe = """
    <table>
      <tr><th>Field</th><th>Value</th></tr>
      <tr><td>Survey</td><td>197/0</td></tr>
      <tr><td>Date</td><td>6/7/2000</td></tr>
      <tr><td>ShortDate</td><td>3/10</td></tr>
      <tr><td>Code</td><td>00124</td></tr>
      <tr><td>Amount</td><td>12.50</td></tr>
      <tr><td>AccountID</td><td>1234567890123456</td></tr>
      <tr><td>MultiLine</td><td>6/7/2000<br/>3 PM</td></tr>
    </table>
    """
    t_safe = parse_html_tables(html_text_safe, default_title="TextSafe")[0]
    safe_path = _BACKEND_DIR / "outputs" / "test_text_safe.xlsx"
    export_tables_to_excel([PageTable(page_number=1, table=t_safe, region_id=1)], safe_path)
    wb_safe = openpyxl.load_workbook(safe_path)
    ws_safe = wb_safe[wb_safe.sheetnames[0]]
    expected_text_rows = [
        (2, "197/0"),
        (3, "6/7/2000"),
        (4, "3/10"),
        (5, "00124"),
        (6, "12.50"),
        (7, "1234567890123456"),
        (8, "6/7/2000\n3 PM"),
    ]
    for row_no, expected_val in expected_text_rows:
        c = ws_safe.cell(row=row_no, column=2)
        assert c.value == expected_val, f"Row {row_no}: expected {expected_val!r}, got {c.value!r}"
        assert c.number_format == "@", f"Row {row_no}: expected '@', got {c.number_format!r}"
    assert ws_safe.row_dimensions[8].height >= 30.0
    safe_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    print("[OK] Excel '@' text-safe preservation verified for dates, fractions, leading/trailing zeros & long IDs.")

    print("\nALL STEP 4 TESTS PASSED!")


if __name__ == "__main__":
    test_excel_export_workflow()
