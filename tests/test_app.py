"""The page's JavaScript against the Python package, and the reading of a visitor's file."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shelflife.forecast import Forecast, flag_forecast, nb_cdf
from shelflife.policy import stock_target

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def node(expression, data=None):
    code = (f"const C=require({json.dumps(str(APP / 'core.js'))});"
            "const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    done = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True,
                          text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def test_same_distribution():
    rng = np.random.default_rng(0)
    cases = [(int(rng.integers(0, 3 * m + 5)), float(m), float(v))
             for m, v in zip(10 ** rng.uniform(-1, 4, 300), 10 ** rng.uniform(-3, 0.6, 300))]
    ours = node("d.map(c=>C.nbCdf(...c))", cases)
    k, m, v = map(np.array, zip(*cases))
    assert np.allclose(ours, nb_cdf(k, m, v), atol=1e-8)


def test_same_order_in_fifty_cases():
    rng = np.random.default_rng(1)
    kind = np.arange(28) % 7
    cases = []
    for i in range(50):
        level, life = 10 ** rng.uniform(0, 2.5), int(rng.choice([1, 2, 4]))
        demand = rng.poisson(level * rng.gamma(4, 0.25, 28))
        stock = rng.poisson(1.1 * level, 28) + 1
        cases.append({"sold": np.minimum(demand, stock).tolist(), "short":
                      (demand >= stock).tolist(), "past": kind.tolist(),
                      "ahead": [int(d) for d in (i + np.arange(life)) % 7],
                      "ratio": float(rng.choice([1, 3, 9])), "life": life})
    theirs = node("d.map(c=>{const f=C.flagForecast(c.sold,c.short,c.past,c.ahead);return "
                  "{mean:f.mean,variance:f.variance,target:C.stockTarget(f.mean,"
                  "f.mean.map(()=>f.variance),c.ratio)}})", cases)
    for case, js in zip(cases, theirs):
        f = flag_forecast(np.array([case["sold"]]), np.array([case["short"]]),
                          np.array(case["past"]), np.array(case["ahead"]))
        assert np.allclose(js["mean"], f.mean[0], rtol=1e-6)
        assert np.isclose(js["variance"], f.variance[0, 0], rtol=1e-6)
        assert js["target"] == stock_target(f, 0, case["life"], case["ratio"])[0]
    assert any(any(c["short"]) for c in cases)


def test_expected_waste_and_lost_sales():
    got = node("C.expected(12,d[0],d[1])", [10.0, 0.2])
    x = np.arange(2000)
    p = np.diff(nb_cdf(np.arange(-1, 2000), 10.0, 0.2))
    assert np.isclose(got["left"], (np.maximum(12 - x, 0) * p).sum())
    assert np.isclose(got["short"], (np.maximum(x - 12, 0) * p).sum())


def read(text, order="dmy", decimal=","):
    return node(f"C.readTable(d,{json.dumps(order)},{json.dumps(decimal)})", text)


def units(values, decimal):
    text = "\n".join(f"2026-01-{i + 1:02d};A;{v};no" for i, v in enumerate(values))
    r = read(text, decimal=decimal)
    return [d["sold"] for d in r["products"]["p:A"]["days"].values()], r


@pytest.mark.parametrize("values,decimal,expected", [
    (["1.234", "900"], ",", [1234, 900]),            # Brazil: thousands
    (["1,234", "900"], ".", [1234, 900]),            # United States: thousands
    (["1.234", "12.5"], ",", [1.234, 12.5]),         # another number shows the decimal point
    (["1.234", "12,5"], ".", [1234, 12.5]),
    (["1.234.567", "2.000"], ".", [1234567, 2000]),
    (["1.234,5", "0.400"], ",", [1234.5, 0.4]),
])
def test_thousands_and_decimals(values, decimal, expected):
    got, r = units(values, decimal)
    assert got == expected
    assert r["unclear"] == sum(v in ("1.234", "1,234", "2.000") for v in values)
    assert r["rounded"] == sum(v % 1 > 0 for v in expected)


def test_file_from_a_brazilian_spreadsheet():
    text = ("\ufeffdata;produto;vendas;faltou\r\n01/02/2026;Pão;1.234,5;não\r\n\r\n;;;\r\n"
            "02/02/2026;Pão;12,5;Sim\r\n02/02/2026;Pão;3;não\r\n31/02/2026;Pão;3;não\r\n"
            "13/02/2026;Leite;-1;não\r\n13/02/2026;Leite;4;talvez\r\n")
    r = read(text, "mdy")
    assert r["order"] == "dmy"
    days = r["products"]["p:Pão"]["days"]
    first = str((np.datetime64("2026-02-01") - np.datetime64("1970-01-01")).astype(int))
    assert days[first] == {"sold": 1234.5, "short": False}
    assert days[str(int(first) + 1)] == {"sold": 15.5, "short": True}
    assert r["repeated"] == 1 and len(r["bad"]) == 3
    assert "p:Leite" not in r["products"]


def test_file_with_commas_and_american_dates():
    r = read('date,product,units,ran out\n2/13/2026,"Milk, 1L","1,234.0",yes\n', "dmy")
    item = r["products"]["p:Milk, 1L"]
    assert r["order"] == "mdy" and list(item["days"].values()) == [{"sold": 1234, "short": True}]


@pytest.mark.parametrize("text", ["", "\n\n", "hello", "a;b;c;d", "date,product\n1,2"])
def test_unusable_files_give_no_products(text):
    assert read(text)["products"] == {}


def test_names_that_are_words_of_the_language():
    r = read("2026-01-01;__proto__;3;no\n2026-01-01;constructor;4;no\n")
    assert sorted(p["name"] for p in r["products"].values()) == ["__proto__", "constructor"]


def history(days, sold=10, step=1, short="no"):
    start = np.datetime64("2026-01-01")
    return "\n".join(f"{start + np.timedelta64(i * step, 'D')};A;{sold + i % 3};{short}" for i in range(days))


def suggest(text):
    return node('C.suggest(C.readTable(d,"dmy").products["p:A"],3,2)', text)


def test_no_suggestion_without_enough_history():
    assert suggest(history(27))["problem"] == "short" and "target" not in suggest(history(27))
    assert suggest(history(28, step=3))["problem"] == "gaps"
    good = suggest(history(28))
    assert "problem" not in good and good["low"] <= good["target"] <= good["high"]
    assert suggest(history(28, short="yes"))["problem"] == "mostly_short"


def table(rows, extra=""):
    return node(f"(r=>Object.values(r.products).map(p=>C.suggest(p,3,2,r.last{extra})))"
                '(C.readTable(d,"dmy"))', "\n".join(rows))


def days(n, name="A", sold=10, start="2026-01-01", step=1, flag="no"):
    return [f"{np.datetime64(start) + np.timedelta64(i, 'D')};{name};{sold};{flag}" for i in range(0, n * step, step)]


def test_days_without_a_line_can_mean_nothing_was_sold():
    rows = days(28, step=2) + days(1, start="2026-02-26")
    ignored, zero = table(rows)[0], table(rows, ",true")[0]
    assert ignored["missing"] > 20 and zero["missing"] == 0
    assert zero["demand"] < 0.7 * ignored["demand"]


def test_all_suggestions_are_for_the_day_after_the_file_ends():
    current, late, old = table(days(40) + days(37, "B") + days(30, "C"))
    assert current["next"] == late["next"]
    assert old["problem"] == "ended" and "target" not in old


def test_a_product_with_many_unread_lines_gets_no_suggestion():
    rows = days(60)
    assert "problem" not in table(rows)[0]
    broken = [r.replace(";no", ";n\ufffdo") if i % 4 else r for i, r in enumerate(rows)]
    assert table(broken)[0]["problem"] == "unread"


def test_absurd_amounts_are_refused():
    assert table(days(30, sold=5_000_000))[0]["problem"] == "large"


def test_unreadable_first_line_is_reported_unless_it_is_a_header():
    assert read("2026/10/01;A;x;no\n2026/10/02;A;3;no")["bad"] == [1]
    assert read("date;product;units;ran out\n2026/10/02;A;3;")["bad"] == []
    assert read("2026/10/02;A;3;")["blank"] == 1


def test_the_app_never_touches_the_network_with_a_file():
    network = r"fetch\(|XMLHttpRequest|sendBeacon|WebSocket|localStorage|new Image|\.src\b"
    core, page = ((APP / f).read_text(encoding="utf-8") for f in ("core.js", "sim.js"))
    assert not re.search(network, core)
    # The page loads the study's results once, by GET, and nothing else.
    assert re.findall(network, page) == ["fetch("]
    assert 'fetch(root.getAttribute("data-src")).then' in page
