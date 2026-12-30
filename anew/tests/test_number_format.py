"""Lesbare Zahlen im Report: Uplift-Kennzahlen liegen bei seltenen Zielereignissen
um 1e-4. Mit fester Stellenzahl (.4f) stand im Report überall „0.0001" und als
Abstand „+0.0000" — Unterschiede zwischen Modellen waren nicht lesbar.

Zusagen:
- Kleine Werte bekommen mindestens drei signifikante Stellen, ohne Exponenten.
- Größere Werte sehen aus wie bisher (vier Nachkommastellen).
- Nebeneinander gelesene Werte teilen sich die Stellenzahl; ein kleiner Abstand
  bleibt als Ziffer sichtbar.
- Im gerenderten Report sind Champion, Zweitplatzierter, historischer Score,
  Rauschband und Ranking bei Qini ≈ 1e-4 unterscheidbar.
"""
import math

import pytest

from rubin.utils.number_format import decimals_for, fmt_diff, fmt_num


class TestFormatter:
    @pytest.mark.parametrize("value, text", [
        (0.000106, "0.000106"), (0.000104, "0.000104"), (0.0019058, "0.00191"), (0.0000999, "0.0000999"),
        (0.0321, "0.0321"), (0.25, "0.2500"), (2.5, "2.5000"), (0, "0.0000"), (-0.00003, "-0.0000300"),
    ])
    def test_small_values_keep_three_significant_digits(self, value, text):
        assert fmt_num(value) == text
        assert "e" not in fmt_num(value)                                  # nie Exponentenschreibweise

    def test_missing_values_become_a_dash(self):
        assert fmt_num(None) == fmt_num(float("nan")) == fmt_num(math.inf) == "\u2013"
        assert fmt_diff(None, 4) == "\u2013"

    def test_group_shares_decimals_and_difference_stays_visible(self):
        d = decimals_for([0.000106, 0.000104])
        assert (fmt_num(0.000106, d), fmt_num(0.000104, d), fmt_diff(0.000002, d)) == ("0.000106", "0.000104", "+0.000002")
        assert fmt_diff(0.0000004, d) == "+0.0000004"                     # kleiner als die Auflösung → eigene Stelle
        assert fmt_diff(0.0, d) == "+0.000000" and fmt_diff(-0.00005, d) == "-0.000050"
        # Größenordnung des größten Werts bestimmt die Stellenzahl
        d = decimals_for([0.001906, 0.000166])
        assert (fmt_num(0.001906, d), fmt_num(0.000166, d)) == ("0.00191", "0.00017")

    def test_ordinary_magnitudes_look_as_before(self):
        assert decimals_for([0.0421, 0.0310]) == 4 and decimals_for([]) == 4 and decimals_for([0, None]) == 4
        assert fmt_diff(0.0111, 4) == "+0.0111"
        assert decimals_for([1e-12]) == 8                                 # gedeckelt


class TestReportWithRareEvents:
    """Werte in der Größenordnung eines echten Laufs mit 0,2 % Abschlussquote."""

    @pytest.fixture()
    def html(self, tmp_path):
        from rubin.reporting.html_report import ReportCollector, generate_html_report
        c = ReportCollector()
        c.config_summary = {"selection_metric": "qini", "higher_is_better": True, "models": ["XLearner", "DRLearner"]}
        c.champion_name = "Ensemble"
        c.model_metrics = {
            "Ensemble": {"qini": 0.000106, "auuc": 0.000207, "policy_value": 0.001906},
            "XLearner": {"qini": 0.000104, "auuc": 0.000202, "policy_value": 0.001903},
            "DRLearner": {"qini": 0.000060, "auuc": 0.000116, "policy_value": 0.001898},
            "NonParamDML": {"qini": 0.000041, "auuc": 0.000080, "policy_value": 0.001880},
        }
        c.data_stats = {"n_rows": 356059, "ate_diff_in_means": 0.002135, "outcome_rate_overall": 0.002207,
                           "treatment_distribution": {"T=0": 174990, "T=1": 181069},
                           "outcome_rates": {"T=0": 0.001097, "T=1": 0.003198}}
        c.heterogeneity_assessment = {
            "heterogeneity": {"color": "#856404", "level": "moderate", "label": "Moderate Heterogenität", "champion": "Ensemble",
                              "champion_qini": 0.000106, "champion_pv": 0.001906, "concentration": 1.3,
                              "n_positive_qini": 4, "n_models": 4,
                              "details": ["Champion-Qini 0.000106 liegt außerhalb des Rauschbands (2σ = ±0.000098)."]},
            "hist_comparison": {"color": "#1a7f37", "label": "Champion übertrifft historischen Score", "level": "beats_both",
                                      "hist_name": "historical_score", "beats_qini": True, "beats_pv": True,
                                      "champion_qini": 0.000106, "hist_qini": 0.000056, "qini_diff": 0.000050,
                                      "champion_pv": 0.001906, "hist_pv": 0.000166, "pv_diff": 0.001740},
        }
        c.qini_noise_info = {"n": 203474, "sd": 0.000049, "lo": -0.000095, "hi": 0.000097, "n_permutations": 200, "grouped": True}
        c.per_file_qini = [
            {"file": "a.sas7bdat", "n": 203474, "treat_rate": 0.5085, "y_rate_t": 0.0030, "y_rate_c": 0.0011, "qini": 0.000106},
            {"file": "b.sas7bdat", "n": 152585, "treat_rate": 0.5085, "y_rate_t": 0.0035, "y_rate_c": 0.0010, "qini": 0.000137},
            {"file": "GESAMT", "n": 356059, "treat_rate": 0.5085, "y_rate_t": 0.0032, "y_rate_c": 0.0011, "qini": 0.000106},
        ]
        c.per_file_qini_champion, c.per_file_qini_hist_name = "Ensemble", "historical_score"
        c.per_file_qini_models = {"Ensemble": {"a.sas7bdat": 0.000106, "b.sas7bdat": 0.000137, "GESAMT": 0.000106},
                                  "historical_score": {"a.sas7bdat": 0.000056, "b.sas7bdat": 0.000098, "GESAMT": 0.000056},
                                  "NonParamDML": {"a.sas7bdat": 0.000041, "b.sas7bdat": 0.000052, "GESAMT": 0.000041}}
        out = tmp_path / "r.html"
        generate_html_report(c, str(out))
        import re
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", out.read_text(encoding="utf-8")))

    def test_champion_and_runner_up_are_distinguishable(self, html):
        assert "qini: 0.000106" in html                                   # Kopfzeile
        assert "+0.000002 vs. XLearner" in html                           # vorher: +0.0000
        for txt in ("0.000106", "0.000104", "0.000060", "0.000041"):      # Ranking und Tabelle
            assert txt in html

    def test_historical_comparison_and_noise_band(self, html):
        assert "Qini: Champion 0.000106 vs. historical_score 0.000056 (+0.000050)." in html
        assert "Policy Value: Champion 0.00191 vs. historical_score 0.00017 (+0.00174)." in html
        assert "[-0.000095, 0.000097]" in html and "2σ = ±0.000098" in html

    def test_per_file_table_and_rates(self, html):
        assert "0.000137" in html and "+0.000050" in html and "0.000052" in html
        assert "0.00110" in html and "0.00320" in html                    # Outcome-Raten je Gruppe
        assert "0.0001 " not in html.replace("0.0001060", "")             # nirgends mehr der gerundete Einheitswert
