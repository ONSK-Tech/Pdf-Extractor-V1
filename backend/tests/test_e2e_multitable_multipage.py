"""
End-to-End Test for Multi-Table and Multi-Page Table Export.
"""
import sys
from pathlib import Path
import openpyxl

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from pipeline import export_documents_tables_to_excel


def test_e2e_multiple_tables_and_multipage(tmp_path):
    p1_html = """
    <table>
      <tr><th>Code</th><th>Description</th></tr>
      <tr><td>A1</td><td>Alpha</td></tr>
    </table>
    """
    p2_html = """
    <table>
      <tr><th>Metric</th><th>Previous Quarter</th><th>Current Quarter</th></tr>
      <tr><td>First call resolution</td><td>74%</td><td>81%</td></tr>
      <tr><td>Escalation rate</td><td>14%</td><td>9%</td></tr>
      <tr><td>Customer satisfaction</td><td>88%</td><td>92%</td></tr>
    </table>
    """
    p3_html = """
    <table>
      <tr><th>Field</th><th>Value</th></tr>
      <tr><td>Contract status</td><td>Active</td></tr>
    </table>
    """

    # Document 1: 3 distinct tables on 3 pages
    doc_distinct = {
        "filename": "column122_distinct.pdf",
        "pages": [
            {"page_number": 1, "regions": [{"type": "table", "region_id": 0, "table_html": p1_html}]},
            {"page_number": 2, "regions": [{"type": "table", "region_id": 9, "table_html": p2_html}]},
            {"page_number": 3, "regions": [{"type": "table", "region_id": 1, "table_html": p3_html}]},
        ]
    }

    # Document 2: Table on Page 1 continuing on Page 2 (same structure), and a distinct table on Page 3
    continuation_p2 = """
    <table border=1>
      <tr><td>Metric</td><td>Previous Quarter</td><td>Current Quarter</td></tr>
      <tr><td>First call resolution</td><td>74%</td><td>81%</td></tr>
      <tr><td>Escalation rate</td><td>14%</td><td>9%</td></tr>
    </table>
    """
    doc_continuation = {
        "filename": "multi_page_report.pdf",
        "pages": [
            # Page 1: Metric table (p2_html has Metric / Prev Q / Curr Q)
            {"page_number": 1, "regions": [{"type": "table", "region_id": 1, "table_html": p2_html}]},
            # Page 2: Continuation of Metric table
            {"page_number": 2, "regions": [{"type": "table", "region_id": 1, "table_html": continuation_p2}]},
            # Page 3: Contract difference table (p3_html)
            {"page_number": 3, "regions": [{"type": "table", "region_id": 1, "table_html": p3_html}]},
        ]
    }

    out_dir = tmp_path
    exported = export_documents_tables_to_excel([doc_distinct, doc_continuation], out_dir)

    print(f"\n[OK] Exported {len(exported)} Excel workbooks:")
    for path in exported:
        print("  -", path)

    # 1. Validate Document 1 Excel
    f1 = out_dir / "excel" / "column122_distinct_tables.xlsx"
    assert f1.exists(), "column122_distinct_tables.xlsx must exist"
    wb1 = openpyxl.load_workbook(f1)
    print(f"\nWorkbook 1 sheets: {wb1.sheetnames}")
    assert len(wb1.sheetnames) == 3, f"Expected 3 sheets, found {len(wb1.sheetnames)}"
    assert "Table_1_p1" in wb1.sheetnames
    assert "Table_2_p2" in wb1.sheetnames
    assert "Table_3_p3" in wb1.sheetnames

    # 2. Validate Document 2 Excel (Multi-page continuation)
    f2 = out_dir / "excel" / "multi_page_report_tables.xlsx"
    assert f2.exists(), "multi_page_report_tables.xlsx must exist"
    wb2 = openpyxl.load_workbook(f2)
    print(f"\nWorkbook 2 sheets: {wb2.sheetnames}")
    # Should be 2 sheets because Page 1 + Page 2 merged!
    assert len(wb2.sheetnames) == 2, f"Expected 2 sheets (merged p1-p2, plus p3), found {len(wb2.sheetnames)}"
    sheet1_name = wb2.sheetnames[0]
    print(f"Merged sheet name: '{sheet1_name}'")
    assert "p1-2" in sheet1_name.lower() or "p1" in sheet1_name.lower()
    ws_merged = wb2[sheet1_name]
    # Check that rows from page 1 and page 2 are combined without duplicate header
    print(f"Combined sheet rows: {ws_merged.max_row}")
    # Page 1 had 4 rows (1 header + 3 data). Page 2 had 2 data rows. Total should be 6 rows (1 header + 5 data)
    assert ws_merged.max_row == 6, f"Expected 6 rows, got {ws_merged.max_row}"

    print("\nALL STEP 6 VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    test_e2e_multiple_tables_and_multipage()
