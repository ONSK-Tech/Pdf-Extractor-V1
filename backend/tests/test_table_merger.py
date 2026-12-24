"""
Test suite for table_export.table_merger.
"""
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from table_export.html_parser import parse_html_tables
from table_export.table_merger import PageTable, merge_multipage_tables, is_continuation


def test_multipage_continuation():
    # Page 1 table
    html_p1 = """
    <table>
      <tr><th>Employee ID</th><th>Name</th><th>Salary</th></tr>
      <tr><td>101</td><td>Rahul</td><td>25,000</td></tr>
      <tr><td>102</td><td>Priya</td><td>30,000</td></tr>
    </table>
    """
    # Page 2 continuation with repeated header
    html_p2 = """
    <table>
      <tr><th>Employee ID</th><th>Name</th><th>Salary</th></tr>
      <tr><td>103</td><td>Amit</td><td>28,000</td></tr>
      <tr><td>104</td><td>Sneha</td><td>32,000</td></tr>
    </table>
    """

    t1 = parse_html_tables(html_p1, default_title="Employees")[0]
    t2 = parse_html_tables(html_p2, default_title="Employees")[0]

    pt1 = PageTable(page_number=1, table=t1, region_id=1, title="Employees")
    pt2 = PageTable(page_number=2, table=t2, region_id=1, title="Employees")

    assert is_continuation(pt1, pt2), "pt2 should be detected as continuation of pt1"

    merged = merge_multipage_tables([pt1, pt2])
    assert len(merged) == 1, f"Expected 1 merged table, got {len(merged)}"
    m = merged[0]
    print(f"[OK] Multi-page table combined. Spanned pages: {m.pages_spanned}")
    print(f"     Combined title: {m.title}")
    print("     Combined DataFrame:")
    print(m.table.df)

    assert len(m.table.df) == 4, f"Expected 4 rows, got {len(m.table.df)}"
    assert list(m.table.df["Employee ID"]) == ["101", "102", "103", "104"]
    assert m.pages_spanned == [1, 2]


def test_different_tables_not_merged():
    # Page 1: Employees
    html_p1 = """
    <table>
      <tr><th>Employee ID</th><th>Name</th><th>Salary</th></tr>
      <tr><td>101</td><td>Rahul</td><td>25,000</td></tr>
    </table>
    """
    # Page 2: Products
    html_p2 = """
    <table>
      <tr><th>Product</th><th>Price</th></tr>
      <tr><td>Laptop</td><td>50000</td></tr>
    </table>
    """
    t1 = parse_html_tables(html_p1, default_title="Employees")[0]
    t2 = parse_html_tables(html_p2, default_title="Products")[0]

    pt1 = PageTable(page_number=1, table=t1, region_id=1)
    pt2 = PageTable(page_number=2, table=t2, region_id=1)

    assert not is_continuation(pt1, pt2), "Different tables must not be considered continuations"

    merged = merge_multipage_tables([pt1, pt2])
    assert len(merged) == 2, f"Expected 2 separate tables, got {len(merged)}"
    print("[OK] Distinct tables kept separate across pages.")


def test_nonconsecutive_pages_not_merged():
    html_p1 = "<table><tr><th>ColA</th></tr><tr><td>Val1</td></tr></table>"
    html_p3 = "<table><tr><th>ColA</th></tr><tr><td>Val2</td></tr></table>"

    t1 = parse_html_tables(html_p1)[0]
    t3 = parse_html_tables(html_p3)[0]

    pt1 = PageTable(page_number=1, table=t1)
    pt3 = PageTable(page_number=3, table=t3)

    assert not is_continuation(pt1, pt3), "Non-consecutive pages (1 and 3) must not merge"
    merged = merge_multipage_tables([pt1, pt3])
    assert len(merged) == 2, "Expected 2 tables because pages are non-consecutive"
    print("[OK] Non-consecutive pages safely kept separate.")


def test_placeholder_and_headerless_tables_not_merged():
    html_p1 = "<table><tr><th>Item</th><th>Qty</th><th>Rate</th></tr><tr><td>Bolt</td><td>10</td><td>5</td></tr></table>"
    html_p2_blank = "<table><tr><td></td><td></td><td></td></tr><tr><td>Note</td><td>2</td><td>8</td></tr></table>"
    html_p2_num = "<table><tr><td>1</td><td>2</td><td>3</td></tr><tr><td>4</td><td>5</td><td>6</td></tr></table>"
    pt1 = PageTable(page_number=1, table=parse_html_tables(html_p1)[0], region_id=1)
    pt2_blank = PageTable(page_number=2, table=parse_html_tables(html_p2_blank)[0], region_id=1)
    pt2_num = PageTable(page_number=2, table=parse_html_tables(html_p2_num)[0], region_id=1)
    assert not is_continuation(pt1, pt2_blank)
    assert not is_continuation(pt1, pt2_num)
    assert len(merge_multipage_tables([pt1, pt2_blank])) == 2
    assert not is_continuation(pt2_blank, PageTable(page_number=3, table=parse_html_tables(html_p2_blank)[0], region_id=1))
    print("[OK] Blank/placeholder/numeric headerless tables are never falsely merged.")


if __name__ == "__main__":
    test_multipage_continuation()
    test_different_tables_not_merged()
    test_nonconsecutive_pages_not_merged()
    test_placeholder_and_headerless_tables_not_merged()
    print("\nALL STEP 3 TESTS PASSED!")
