"""Claim verifier (claim-verifier spec): split, numbers and formulas in code, judge, re-search, labels."""

import pytest
from fastapi.testclient import TestClient

from conftest import CONNECT_ERROR, content, finish, tool_call
from haisenberg.agent import Agent
from haisenberg.l1.store import ArticleRecord, Citation, CompoundRecord, L1Store
from haisenberg.l2.store import PassageRecord
from haisenberg.server import create_app
from haisenberg.llm import estimate_tokens
from haisenberg.tools import Knowledge, Source, Sources
from haisenberg.verifier import (
    CORRECTED,
    NO_CLAIM,
    REMOVED,
    SUPPORTED,
    UNVERIFIED,
    Claim,
    calculator_results,
    carry_forward,
    code_check,
    computation,
    correction_of,
    echoes,
    fix_answer_lines,
    fix_arithmetic,
    is_computation,
    minimal_edit,
    origins,
    parse_fixes,
    parse_verdicts,
    quoted,
    quoted_support,
    read_formulas,
    read_numbers,
    reference_conflict,
    render,
    results,
    run_checkers,
    Verifier,
    split_claims,
    unconfirmed,
    verdict_tokens,
    writes_arithmetic,
)
from test_server import chat, events

# --- split -----------------------------------------------------------------------------------------


def texts(draft):
    return [c.text for c in split_claims(draft)]


def test_sentences_and_list_items():
    draft = "Caffeine is C8H10N4O2 [S1]. Its molar mass is 194.19 g/mol.\n- It is a stimulant, e.g. in coffee.\n"
    claims = split_claims(draft)
    assert [c.text for c in claims] == [
        "Caffeine is C8H10N4O2 [S1].", "Its molar mass is 194.19 g/mol.", "It is a stimulant, e.g. in coffee.",
    ]
    assert claims[0].cites == ["S1"] and claims[1].cites == []
    assert all(draft[c.start : c.end] == c.text for c in claims)


def test_not_claims():
    draft = "## Result\n**Working:**\n```\nx = 1.5 * 2\n```\n$$M = 194.19$$\n| a | 1 |\nWhy?\nOk.\n"
    assert texts(draft) == []


def test_trailing_citation_and_abbreviations():
    draft = "Ethanol boils at approx. 78 °C. [S1] Water boils at 100 °C [S2]. It is a liquid, i.e. not a gas."
    assert texts(draft) == [
        "Ethanol boils at approx. 78 °C. [S1]", "Water boils at 100 °C [S2].", "It is a liquid, i.e. not a gas.",
    ]
    assert split_claims(draft)[0].cites == ["S1"]


def test_numbered_list_and_quote_markers():
    assert texts("1. The value is 6.626e-34 J s.\n> Speed of light is 299 792 458 m/s.") == [
        "The value is 6.626e-34 J s.", "Speed of light is 299 792 458 m/s.",
    ]


def test_labelled_answer_and_verdict_lines_are_not_claims():
    draft = ("A1: S2, S4 and S7\n- **A2:** Correct, the sample weighs 3.1 g.\n**B3**: 42 kJ\nClaim D: Incorrect, it is 5 g.\n"
             "Statement 2: false, see 12 mL\n(c): it is 7 g heavier\nNote: water boils at 100 °C [S1].\nА1: 4,2 г\n")
    assert len(split_claims(draft)) == 7  # the Russian line has no Latin letter: never a claim
    assert [c.text for c in split_claims(draft, skip_labelled=True)] == ["Note: water boils at 100 °C [S1]."]


def test_bare_labels_are_not_claims():
    draft = "**S3. Harbour Instruments Ltd was founded in 1994.** ✗ WRONG\n**C2.\n- A1)\nVitamin B12. H2O.\n"
    assert texts(draft) == ["Harbour Instruments Ltd was founded in 1994.** ✗ WRONG", "Vitamin B12.", "H2O."]


RUSSIAN = "Молярная масса аспирина составляет 180,159 г/моль [S1]. Это белое вещество."


def test_claims_in_any_script():
    claims = split_claims(RUSSIAN, any_script=True)
    assert [c.text for c in claims] == ["Молярная масса аспирина составляет 180,159 г/моль [S1].",
                                        "Это белое вещество."]
    assert claims[0].cites == ["S1"] and all(RUSSIAN[c.start : c.end] == c.text for c in claims)


def test_claims_any_script_off_needs_a_latin_letter():
    assert split_claims(RUSSIAN) == [] and split_claims(RUSSIAN, any_script=False) == []
    assert texts("Формула воды — H2O.") == ["Формула воды — H2O."]


def test_claims_any_script_needs_a_letter():
    assert split_claims("- 3,01 × 10²³\n- 6,02 · 10²³ = 2 × 3,01 · 10²³\n", any_script=True) == []


def test_claims_any_script_keeps_the_other_rules():
    draft = ("## Ход работы\n**Оборудование:**\n```\nm = 4,2 г\n```\n$$M = 18$$\n| вода | 18 г/моль |\nПочему?\n"
             "Да.\n**С2.\nА1: 4,2 г\n")
    assert texts(draft) == [] and [c.text for c in split_claims(draft, any_script=True)] == ["А1: 4,2 г"]
    assert split_claims(draft, skip_labelled=True, any_script=True) == []


def test_claims_any_script_in_english_drafts():
    draft = "Ethanol boils at approx. 78 °C. [S1] Water boils at 100 °C [S2].\n- η ≈ 75 %\n"
    assert texts(draft) == ["Ethanol boils at approx. 78 °C. [S1]", "Water boils at 100 °C [S2]."]
    assert [c.text for c in split_claims(draft, any_script=True)] == [*texts(draft), "η ≈ 75 %"]
    assert split_claims(PUMP_DRAFT, any_script=True) == split_claims(PUMP_DRAFT)


# --- numbers and formulas --------------------------------------------------------------------------


@pytest.mark.parametrize("text, value", [
    ("c = 299 792 458 m/s", 299792458),
    ("about 10,000 K", 10000),
    (r"$2\,450$ J", 2450),
    ("h = 6.626 070 15 e-34 J Hz^-1", 6.62607015e-34),
    ("m_e = 9.109 383 7139 × 10^-31 kg", 9.1093837139e-31),  # CODATA: the last group may have four digits
    ("m_e = 9.109 383 7139\xa0× 10^-31 kg", 9.1093837139e-31),  # thin and no-break spaces
    ("h = 6.626e-34", 6.626e-34),
    ("h = 6.626 × 10^-34 J s", 6.626e-34),
    ("h = 6.626×10⁻³⁴ J·s", 6.626e-34),
    (r"$6.626 \times 10^{-34}$", 6.626e-34),
    ("melts at −114 °C", -114),
    ("78.37 °C", 78.37),
])
def test_number_notations(text, value):
    (n,) = read_numbers(text)
    assert n.value == pytest.approx(value)


@pytest.mark.parametrize("text, values", [
    ("1.5 1000 K", [1.5, 1000]),  # a four-digit group only after a three-digit one
    ("0.1234 5678", [0.1234, 5678]),
])
def test_four_digits_after_a_decimal_are_another_number(text, values):
    assert [n.value for n in read_numbers(text)] == pytest.approx(values)


@pytest.mark.parametrize("text, spans", [
    ("23.4 / 23.75 × 100 = 98.5 %", ["23.4", "23.75", "100", "98.5"]),  # × 100 is no exponent
    ("x × 103 and 2 x 100", ["103", "2", "100"]),
    ("1.6×10-19 C", ["1.6×10-19"]),  # a minus right after the 10 is one
    ("3 x 10**8 m/s", ["3 x 10**8"]),
])
def test_times_ten_needs_a_written_exponent(text, spans):
    assert [text[n.start : n.end] for n in read_numbers(text)] == spans


def test_numbers_beyond_float_range_are_skipped():
    assert [n.value for n in read_numbers("1e999 J, or 2 × 10^400 J, and 5 J")] == [5]


def test_digits_in_words_are_not_numbers():
    assert read_numbers("Carbon-14 decays to nitrogen-14 [S2] in C8H10N4O2 and U-235.") == []


def test_precision_of_a_number():
    (n,) = read_numbers("194.2 g/mol")
    assert n.half == pytest.approx(0.05) and n.decimals == 1
    (n,) = read_numbers("3 × 10^8 m/s")
    assert n.half == pytest.approx(0.5e8) and n.scientific


def test_formulas():
    assert [h for h, _, _ in read_formulas("ethanol, CH3CH2OH or C₂H₆O, not NaCl [S1]")] == ["C2H6O", "C2H6O"]


# --- code checks -----------------------------------------------------------------------------------


@pytest.fixture
def store(built_store):
    return L1Store(built_store)


def sources_with(store, *records):
    s = Sources()
    for r in records:
        s.add("x", r, r.passage("", 1500))
    return s


def claim(text):
    return split_claims(text)[0]


def test_rounded_molar_mass_supported(store):
    caffeine = store.lookup_compound("caffeine")[0]
    s = sources_with(store, caffeine)
    outcome, ids, fixed, note = code_check(claim("The molar mass of caffeine is 194.2 g/mol [S1]."), s, 0.001)
    assert (outcome, ids, fixed) == (SUPPORTED, ["S1"], None) and "194.2" in note


def test_wrong_molar_mass_fixed(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0])
    outcome, ids, fixed, _ = code_check(claim("Caffeine has a molar mass of 180.16 g/mol [S1]."), s, 0.001)
    assert outcome == CORRECTED and ids == ["S1"] and "194.19 g/mol" in fixed and "180.16" not in fixed


def test_constant_in_scientific_notation_supported_uncited(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0], store.lookup_constant("Planck constant")[0])
    outcome, ids, _, _ = code_check(claim("The quantum of action is h = 6.626 × 10⁻³⁴ J·s."), s, 0.001)
    assert outcome == SUPPORTED and ids == ["S2"]


def test_wrong_constant_fixed(store):
    s = sources_with(store, store.lookup_constant("Planck constant")[0])
    outcome, ids, fixed, _ = code_check(claim("The Planck constant is 6.26 × 10^-34 J s [S1]."), s, 0.001)
    assert outcome == CORRECTED and "6.626 × 10^-34" in fixed


def test_compound_value_needs_citation_or_name(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0])
    assert code_check(claim("Some substance has a molar mass of 194.19 g/mol."), s, 0.001) is None
    assert code_check(claim("Caffeine has a molar mass of 194.19 g/mol."), s, 0.001)[0] == SUPPORTED


def test_formula_support_and_contradiction(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0])
    assert code_check(claim("The formula of caffeine is C8H10N4O2 [S1]."), s, 0.001)[0] == SUPPORTED
    outcome, _, fixed, _ = code_check(claim("The formula of caffeine is C8H10N4O3 [S1]."), s, 0.001)
    assert outcome == CORRECTED and "C8H10N4O2" in fixed


def test_melting_point_citing_a_compound_goes_to_the_judge(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0])
    assert code_check(claim("Caffeine melts at 235 °C [S1]."), s, 0.001) is None


def test_every_number_must_match(store):
    s = sources_with(store, store.lookup_compound("caffeine")[0])
    assert code_check(claim("Caffeine (194.19 g/mol) is found in 95 mg per cup [S1]."), s, 0.001) is None


# c3: a record's number counts only as the same quantity: its unit (or an equal one) and its property.


@pytest.mark.parametrize("text", [
    "The Planck constant is 6.626e-34 J s [S1].",
    "The Planck constant is 6.626 × 10⁻³⁴ J·s [S1].",
    "The Planck constant is 6.626e-34 J Hz^-1 [S1].",
    "The Planck constant is 6.626e-34 J/Hz [S1].",
    r"The Planck constant is $6.626 \times 10^{-34}\,\mathrm{J\,s}$ [S1].",
    "The Planck constant is 6.626e-34 kg m² s⁻¹ [S1].",
    "The Planck constant is 6.626e-34 [S1].",
])
def test_equal_unit_spellings_supported(store, text):
    s = sources_with(store, store.lookup_constant("Planck constant")[0])
    assert code_check(claim(text), s, 0.001)[:2] == (SUPPORTED, ["S1"])


@pytest.mark.parametrize("text", [
    "The speed of light in vacuum is 299 792 458 m/s [S1].",
    "The speed of light in vacuum is 299 792 458 m s⁻¹ [S1].",
    "The speed of light in vacuum is 299 792 458 metres per second [S1].",
])
def test_speed_spellings_supported(store, text):
    s = sources_with(store, store.lookup_constant("speed of light in vacuum")[0])
    assert code_check(claim(text), s, 0.001)[0] == SUPPORTED


@pytest.mark.parametrize("text", [
    "The Planck constant is 6.626e-34 eV s [S1].",  # right number, another unit
    "The quantum of action is h = 6.626 × 10⁻³⁴ eV·s.",
])
def test_right_number_wrong_unit_not_supported(store, text):
    s = sources_with(store, store.lookup_constant("Planck constant")[0])
    assert code_check(claim(text), s, 0.001) is None


@pytest.mark.parametrize("text", [
    "Ethanol boils at 46.07 °C [S1].",
    "Ethanol boils at 46.07 [S1].",
    "The density of ethanol is 46.07 g/mol [S1].",
    "A flask holds 46.07 g of ethanol [S1].",
])
def test_record_value_of_another_property_not_supported(store, text):
    s = sources_with(store, store.lookup_compound("ethanol")[0])
    assert code_check(claim(text), s, 0.001) is None


def test_two_masses_of_one_compound(store):
    s = sources_with(store, store.lookup_compound("sodium chloride")[0])  # 58.44 g/mol, monoisotopic 57.96 Da
    both = "Sodium chloride has a molar mass of 58.44 g/mol and a monoisotopic mass of 57.96 Da [S1]."
    assert code_check(claim(both), s, 0.001)[0] == SUPPORTED
    outcome, _, fixed, _ = code_check(claim("The monoisotopic mass of sodium chloride is 58.44 Da [S1]."), s, 0.001)
    assert outcome == CORRECTED and fixed == "The monoisotopic mass of sodium chloride is 57.96 Da [S1]."
    outcome, _, fixed, _ = code_check(claim("The molar mass of sodium chloride is 57.96 g/mol [S1]."), s, 0.001)
    assert outcome == CORRECTED and fixed == "The molar mass of sodium chloride is 58.44 g/mol [S1]."


def compound(title, formula, molar_mass, mono, synonyms=()):
    return CompoundRecord(len(title), title, formula, molar_mass, None, mono, list(synonyms), "name", ["chemistry"],
                          Citation("pubchem", "p", "1", "CC0", {}, f"https://pubchem/{title}"))


WATER_C, ACID_C = compound("Water", "H2O", 18.015, 18.0106), compound("Sulfuric acid", "H2SO4", 98.08, 97.967)
ETHANOL_C = compound("Ethanol", "C2H6O", 46.07, 46.042)


@pytest.mark.parametrize("records, text", [  # a number of another substance than the cited record's
    ((ACID_C,), "My calculation: Cu (63.546) + S (32.065) + 4×O (63.996) + 5×H₂O (90.075) = 249.682 g/mol [S1]."),
    ((ACID_C,), "The molar mass of CuSO4·5H2O is 249.68 g/mol [S1]."),  # recorded m2 c03-s3-01: "fixed" to 98.08
    ((WATER_C,), "Ethanol (46.07 g/mol) is heavier than water [S1]."),
    ((WATER_C,), "Heavy water D2O has a molar mass of 20.03 g/mol [S1]."),
    ((WATER_C,), "Water and ethanol have molar masses of 18.015 g/mol and 46.07 g/mol [S1]."),
    ((WATER_C,), "The hydrate holds 5 waters, 5 × 18.015 = 90.08 g/mol [S1]."),  # a computed result
    ((ACID_C, WATER_C), "Sulfuric acid (98.08 g/mol) is mixed with water (18.02 g/mol) [S1][S2]."),
    ((ACID_C,), "H2SO4 + 2NaOH: the salt Na2SO4 has a molar mass of 142.04 g/mol [S1]."),
    ((ETHANOL_C,), "Methanol (32.04 g/mol) is lighter than ethanol [S1]."),
])
def test_numbers_of_other_substances_not_corrected(records, text):
    s = Sources()
    for r in records:
        s.add("x", r, r.passage("", 1500))
    found = code_check(claim(text), s, 0.005)
    assert found is None or found[0] != CORRECTED


@pytest.mark.parametrize("text, fixed", [
    ("Water has a molar mass of 19.5 g/mol [S1].", "Water has a molar mass of 18.0 g/mol [S1]."),
    ("M(H2O) = 19.5 g/mol [S1].", "M(H2O) = 18.0 g/mol [S1]."),  # an assignment is no computation
])
def test_wrong_value_of_the_named_substance_still_corrected(text, fixed):
    s = Sources()
    s.add("x", WATER_C, WATER_C.passage("", 1500))
    outcome, _, out, _ = code_check(claim(text), s, 0.005)
    assert (outcome, out) == (CORRECTED, fixed)


@pytest.mark.parametrize("text", [
    "Light covers 299 792 458 m per second, about 1.08e9 km per hour [S1].",  # a derived number in another unit
    "Sound travels at 343 m/s, far slower than light [S1].",  # another speed: same unit, not the constant's size
    "The ratio is 7.1e-3 [S2].",  # a pure number: corrected only when the constant is named
    "The fine-structure constant is about 1/137 [S2].",  # named, but not a number of its size
    "The speed of light in vacuum (one of 7 defining constants) is 299 792 458 m/s [S1].",
])
def test_other_quantities_not_corrected(store, text):
    s = sources_with(store, store.lookup_constant("speed of light in vacuum")[0],
                     store.lookup_constant("fine-structure constant")[0])
    assert code_check(claim(text), s, 0.001) is None


@pytest.mark.parametrize("text, expected", [
    ("The speed of light in vacuum is 3.10 × 10^8 m/s [S1].", "2.998 × 10^8 m/s"),
    ("c = 3.10 × 10^8 m/s [S1].", "2.998 × 10^8 m/s"),  # the record's unit and the same size
    ("The fine-structure constant is 7.1e-3 [S2].", "7.297 × 10^-3"),  # named
])
def test_wrong_value_of_the_same_quantity_corrected(store, text, expected):
    s = sources_with(store, store.lookup_constant("speed of light in vacuum")[0],
                     store.lookup_constant("fine-structure constant")[0])
    outcome, _, fixed, _ = code_check(claim(text), s, 0.001)
    assert outcome == CORRECTED and expected in fixed


def test_unit_checks_switched_off(store):
    s = sources_with(store, store.lookup_constant("speed of light in vacuum")[0],
                     store.lookup_constant("fine-structure constant")[0])
    derived = claim("Light covers 299 792 458 m per second, about 1.08e9 km per hour [S1].")
    assert code_check(derived, s, 0.001, units=False)[0] == CORRECTED  # by magnitude alone, as before
    assert code_check(claim("Some ratio is 7.297e-3."), s, 0.001, units=False)[0] == SUPPORTED
    assert code_check(claim("Some ratio is 7.297e-3."), s, 0.001) is None


PUMP_TASK = "A pump lifts 0.04 m³/s of water by 6 m; its motor gives 2.2 kW. Is the motor big enough?"
PUMP_DRAFT = (
    "P = 1000 × 9.81 × 0.04 × 6 = 2354 W [S1]. So 2354 W is more than the 2.2 kW of the motor. "
    "The margin is (2.2 − 2.354)/2.354 = −6.5 %. A motor of 2.2 kW is too small. "
    "Water has a density of 1000 kg/m³ [S1]. The pump lifts 0.04 m³/s."
)


def test_computations_are_recognised():
    claims = split_claims(PUMP_DRAFT)
    given, computed = [n.value for n in read_numbers(PUMP_TASK)], results(PUMP_DRAFT)
    assert computed == [2354, -6.5]  # "= 1000 × …" starts an expression: not a result
    # equation; computed vs given; equation; only given numbers; a value of a source; restated given data
    assert [is_computation(c, given, computed, 0.001) for c in claims] == [True, True, True, False, False, False]


# --- only written arithmetic is a computation (verifier.computation_needs_arithmetic) -------------------


def sentence(text):
    return Claim(1, 0, len(text), text, [])


def test_the_kinds_of_computation():
    claims = split_claims(PUMP_DRAFT)
    given, worked = [n.value for n in read_numbers(PUMP_TASK)], results(PUMP_DRAFT, arithmetic=True)
    assert worked == [2354, -6.5]
    # arithmetic; its result next to the task's number; arithmetic; the task's number; a source's value; the task's
    assert [computation(c, given, worked, 0.001) for c in claims] == ["arithmetic", "restated", "arithmetic", "", "", ""]
    assert computation(sentence("Given: Q = 0.04 m³/s and h = 6 m."), given, worked, 0.001) == "given"
    assert computation(sentence("Given: Q = 0.04 m³/s and g = 9.81 m/s²."), given, worked, 0.001) == ""  # 9.81: not the task's
    assert computation(sentence("The motor is too small."), given, worked, 0.001) == ""  # no number
    # a number of the task stays the task's when a calculation returns it too (here 6): no result, so a claim
    assert computation(sentence("The lift of 6 m is the larger part of the head."), given, [*worked, 6], 0.001) == ""
    assert computation(sentence("So 2354 W for a lift of 6 m."), given, [*worked, 6], 0.001) == "restated"


@pytest.mark.parametrize("text", [
    "The gas constant is R = 0.08206 L·atm/(mol·K).",  # a value written with a sign
    "Red LED forward voltage ≈ 2.0 V.",
    "The pH must stay < 7.",
    "The Bohr radius is 5.29 × 10⁻¹¹ m [S1].",  # scientific notation: the power of ten is no operation
    "k = 1.38 \\times 10^{-23} J/K",
    "Keep the bath at 70–80 °C.",  # ranges
    "Heat for 10 - 15 minutes.",
    "The frequency is f = 1.44 / ((R1 + 2 R2) C).",  # a formula in letters
    "n = (3.5 atm × 12 L) / (0.08206 × 298 K)",  # an expression without its result
    "Cut a 10 × 20 cm sheet of foil.",  # a size
    "4 Fe + 3 O₂ → 2 Fe₂O₃ is balanced.",  # a reaction equation
    "Use a 3 × 5 cm strip of magnesium (m = 0.1 g).",  # joined numbers, and a value with a name of its own
    "Set the supply to 12 V / 2 A and check that V_out = 5 V.",
    "Your formula: Vout = 1.25 × (1 + R1/R2) with R1 = 240 Ω and R2 = 720 Ω.",
    "Cut a 3 × 5 cm strip and note that its mass m = 0.1 g.",
    "At 25 °C, Kw = 1.0 × 10⁻¹⁴.",  # a name before the sign, not a number
    "x = 3, y = 4",  # a comma after a number ends what the sign follows
    "Regulator U12 dropout ≈ 2 V.",  # the digits of a name are no number
])
def test_stated_values_are_not_arithmetic(text):
    assert not writes_arithmetic(text)
    assert computation(sentence(text), [], results(text, arithmetic=True), 0.001) == ""


@pytest.mark.parametrize("text", [
    "n = 42 / 24.464 = 1.72 mol.",
    "0.046 mol × 130.19 g/mol = 6.0 g",  # a unit between a number and its operator
    "The density is 54.0 g / 20.0 cm³ = 2.70 g/cm³.",
    "The margin is (2.2 − 2.354)/2.354 = −6.5 %.",
    "10 g tea × 0.03 (3% average) = **0.30 g**",  # a remark in brackets before the sign
    "n = \\frac{0.707}{0.469} \\approx 1.51",
    "Monthly rate = $0.042 \\div 12 = 0.0035$",
    "72 \\text{ км/ч} \\times 0{,}5 \\text{ ч} = 36 \\text{ км}.",
    "Масса: 0,046 моль × 130,19 г/моль = 6,0 г.",
    "Cut a 10 × 20 cm sheet; its area is 10 cm × 20 cm = 200 cm².",
])
def test_written_arithmetic_has_its_result(text):
    assert writes_arithmetic(text) and computation(sentence(text), [], [], 0.001) == "arithmetic"


@pytest.mark.parametrize("text", [
    "T = 25 °C = 298.15 K",  # a conversion
    "Сечение: S = 0,5 мм² = 0,5 × 10⁻⁶ м²",
    "pH = -log(0,002) ≈ 2,699",  # a function value
    "n = 1.7166 mol ≈ 1.72 mol",  # a rounding
    "4:30 AM minus 45 minutes = 3:45 AM.",  # arithmetic in words
    "7 = 4 + 2 + 1",  # a result before its expression
    "1 inch = 2.54 cm.",  # a unit identity too: no property of the text tells it from a conversion
])
def test_a_number_on_both_sides_of_the_sign_is_a_derivation(text):
    assert writes_arithmetic(text) and computation(sentence(text), [], [], 0.001) == "arithmetic"


def test_a_result_under_its_expression():
    draft = ("E = (6.626 × 10⁻³⁴ × 2.998 × 10⁸) / (532 × 10⁻⁹)\n\n**E ≈ 3.73 × 10⁻¹⁹ J**\n"
             "R = 8.314 J/(mol·K)\nR = 0.08206 L·atm/(mol·K)\nλ = 532 nm")
    assert results(draft, arithmetic=True) == [pytest.approx(3.73e-19)]  # under a value or another name: stated
    claims = split_claims(draft)
    # the expression without its result, the value under it, two stated values of one name, a value of another name
    assert [computation(c, [], results(draft, arithmetic=True), 0.001) for c in claims] == ["", "restated", "", "", ""]


def test_a_result_stands_behind_written_arithmetic():
    draft = ("R = 0.08206 L·atm/(mol·K) and t = 8.02 days. Then n = 42 / 24.464 = 1.72 mol, "
             "so V \\approx 3 × 1.72 \\approx 5.16 L.")
    assert results(draft) == [0.08206, 8.02, 1.72]  # as before: every number after a sign
    assert results(draft, arithmetic=True) == [1.72, 5.16]  # a stated value is no result of the answer


def test_calculator_results():
    text = "9 - 2 = 7\n7 / 0.02 = 350\nweekday(2026-10-29) = Thursday\nsqrt(-1): error\n2 / 3 = 0.6666666667"
    assert calculator_results(text) == [7, 350, 0.6666666667]
    assert calculator_results("Error: arguments are not valid JSON") == []


def test_where_the_numbers_of_a_computation_come_from():
    held = [("S1", [44.097, 2019]), ("S2", [44.097])]
    numbers = origins(sentence("So 50 g / 44.097 g/mol = 1.134 mol, and 1.134 × 0.08206 L·atm/(mol·K) × 12 = 1.117."),
                      [50], [1.134, 1.117], held, 0.001)
    assert numbers == [
        {"number": "50", "unit": "g", "origin": "given"},
        {"number": "44.097", "unit": "g/mol", "origin": "source", "id": "S1"},  # the first source that holds it
        {"number": "1.134", "unit": "mol", "origin": "result"},
        {"number": "1.134", "origin": "result"},
        {"number": "0.08206", "unit": "L·atm", "origin": "assumed"},  # no task, source or result holds it
        {"number": "12", "origin": "factor"},  # a whole number up to 12, or a power of ten
        {"number": "1.117", "origin": "result"},
    ]
    assert [n["origin"] for n in origins(sentence("That is 1000 × 13 × 0.5."), [], [], [], 0.001)] == [
        "factor", "assumed", "assumed"]


# --- judge reply -----------------------------------------------------------------------------------


def test_parse_verdicts():
    reply = "C1: supports S1\n**C2** - contradicts S2 | Ethanol boils at 78.23 °C.\nC3: no_claim\nC4: supports S9\nnoise"
    v = parse_verdicts(reply, {"S1", "S2"})
    assert v[1] == ("supports", ["S1"], None)
    assert v[2] == ("contradicts", ["S2"], "Ethanol boils at 78.23 °C.")
    assert v[3][0] == "no_claim" and v[4][0] == "not_said" and 5 not in v


# --- labels ----------------------------------------------------------------------------------------


def test_mixed_answer_rendering():
    draft = "Caffeine is a stimulant [S2]. It is bitter.\n- Its mass is 180 g/mol [S1].\n- It is blue [S3].\nHope this helps."
    c = split_claims(draft)
    c[0].outcome, c[0].ids = SUPPORTED, ["S2"]
    c[1].outcome = UNVERIFIED
    c[2].outcome, c[2].ids, c[2].fixed = CORRECTED, ["S1"], "Its mass is 194.19 g/mol [S1]."
    c[3].outcome, c[3].ids = REMOVED, ["S3"]
    c[4].outcome = NO_CLAIM
    out = render(draft, c)
    assert out.startswith("Caffeine is a stimulant [S2]. It is bitter *(unverified)*.\n"
                          "- Its mass is 194.19 g/mol *(corrected from [S1])*.\nHope this helps.")
    assert "blue" not in out
    assert out.endswith("*Verification: 4 claims: 1 supported, 1 unverified, 1 corrected, 1 removed.*")


def test_plain_mixed_answer_rendering():
    draft = "Caffeine is a stimulant [S2]. It is bitter.\n- Its mass is 180 g/mol [S1].\n- It is blue [S3].\nHope this helps."
    c = split_claims(draft)
    c[0].outcome, c[0].ids = SUPPORTED, ["S2"]
    c[1].outcome = UNVERIFIED
    c[2].outcome, c[2].ids, c[2].fixed = CORRECTED, ["S1"], "Its mass is 194.19 g/mol [S1]."
    c[3].outcome, c[3].ids = REMOVED, ["S3"]
    c[4].outcome = NO_CLAIM
    assert render(draft, c, annotated=False) == (
        "Caffeine is a stimulant. It is bitter.\n- Its mass is 194.19 g/mol.\nHope this helps."
    )


# --- through the loop -------------------------------------------------------------------------------


@pytest.fixture
def knowledge(cfg, built_store):
    return Knowledge(L1Store(built_store), cfg)


@pytest.fixture
def client(cfg, fake, knowledge):
    """Annotated answers: these tests read the labels (the plain default is tested below)."""
    cfg.verifier.answer_style = "annotated"
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        yield c


def deltas(r):
    return [e["choices"][0]["delta"] for e in events(r.text) if e != "[DONE]"]


def answer(r):
    return "".join(d.get("content", "") for d in deltas(r))


def reasoning_text(r):
    return "".join(d.get("reasoning_content", "") for d in deltas(r))


SEARCH_ETHANOL = [tool_call("search_knowledge", '{"query": "ethanol"}', call_id="c1"), finish("tool_calls")]


def test_verification_off(cfg, fake, built_store):
    cfg.reasoning_policy.enable_multi_hop_verification = False
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a liquid [S1].")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), Knowledge(L1Store(built_store), cfg))) as c:
        r = chat(c)
    assert len(fake.requests) == 2 and "Verification" not in answer(r)


def test_batched_judge_and_order_of_the_stream(client, fake, cfg):
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is a volatile, flammable, colorless liquid [S1]. It is blue [S1]. Let me know more.")],
        [content("C1: supports S1\nC2: contradicts S1 | Ethanol is colorless.\nC3: no_claim")],
    ]
    r = chat(client, [{"role": "user", "content": "What is ethanol?"}])
    judge = fake.bodies[2]
    assert len(fake.requests) == 3
    assert judge["messages"][0] == {"role": "system", "content": cfg.verifier.judge_prompt}
    user = judge["messages"][1]["content"]
    assert user.startswith("Question: What is ethanol?") and "[S1] Ethanol\n" in user
    assert "C1: Ethanol is a volatile, flammable, colorless liquid." in user and "[S1]." not in user
    for k, v in cfg.verifier.request.items():
        assert judge[k] == v
    assert "tools" not in judge and "chat_template_kwargs" not in fake.bodies[0]
    text = answer(r)
    assert text.startswith("Ethanol is a volatile, flammable, colorless liquid [S1]. Ethanol is colorless "
                           "*(corrected from [S1])*. Let me know more.")
    assert "*Verification: 2 claims: 1 supported, 0 unverified, 1 corrected, 0 removed.*" in text
    assert "\n\nSources:\n- [S1] Ethanol" in text
    kinds = [next(iter(d)) for d in deltas(r) if d]
    assert kinds[-1] == "content" and kinds.count("content") == 1
    steps = reasoning_text(r)
    assert "Verification: 3 claims" in steps and "C2 judge: contradicts S1" in steps


def test_plain_answer_is_silent(cfg, fake, knowledge):
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is a volatile, flammable, colorless liquid [S1]. It is blue [S1]. Let me know more.")],
        [content("C1: supports S1\nC2: contradicts S1 | Ethanol is colorless.\nC3: no_claim")],
    ]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "Ethanol is a volatile, flammable, colorless liquid. Ethanol is colorless. Let me know more."
    steps = reasoning_text(r)  # the trace stays in the reasoning block
    assert "C2 judge: contradicts S1" in steps and "C2 corrected from S1" in steps


def test_found_on_re_search(client, fake):
    fake.scripts = [
        [content("Benzene boils at 80.1 °C.")],  # no tool call, no citation: straight to re-search
        [content("C1: supports S1")],
    ]
    r = chat(client)
    assert len(fake.requests) == 2  # draft + one judge call (the first judge is skipped: nothing cited)
    assert "Benzene boils at 80.1 °C [S1]." in answer(r)
    assert "re-search C1" in reasoning_text(r)


def test_still_unsupported(client, fake):
    fake.scripts = [[content("Benzene boils at 80.1 °C.")], [content("C1: not_said")]]
    assert "Benzene boils at 80.1 °C *(unverified)*." in answer(chat(client))


def test_judge_failure_leaves_claims_unverified(client, fake, caplog):
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a colorless liquid [S1].")], CONNECT_ERROR, CONNECT_ERROR]
    r = chat(client)
    assert r.status_code == 200 and "[DONE]" in r.text
    assert "*(unverified)*" in answer(r) and "judge failed" in reasoning_text(r)


def test_code_check_needs_no_judge(client, fake):
    fake.scripts = [
        [tool_call("lookup_compound", '{"query": "caffeine"}', call_id="c1"), finish("tool_calls")],
        [content("The molar mass of caffeine is 194.19 g/mol [S1].")],
    ]
    r = chat(client)
    assert len(fake.requests) == 2
    assert answer(r).startswith("The molar mass of caffeine is 194.19 g/mol [S1].\n\n*Verification: 1 claim: 1 supported")


@pytest.mark.anyio
async def test_report_for_in_process_callers(cfg, fake, knowledge):
    fake.scripts = [[content("Benzene boils at 80.1 °C.")], [content("C1: supports S1")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(
        [{"role": "user", "content": "q"}])]
    report = next(i["verification"] for i in items if "verification" in i)
    assert report["counts"] == {"supported": 1, "unverified": 0, "corrected": 0, "removed": 0}
    assert report["claims"][0]["ids"] == ["S1"]


async def _report(cfg, fake, knowledge):
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(
        [{"role": "user", "content": "What is ethanol?"}])]
    return next(i["verification"] for i in items if "verification" in i)


@pytest.mark.anyio
async def test_report_holds_what_each_judge_call_saw(cfg, fake, knowledge):
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is a colorless liquid [S1]. Benzene boils at 80.1 °C. Let me know more.")],
        [content("C1: supports S1\nC2: not_said\nC3: no_claim")],  # the claims against the passage they cite
        [content("C2: supports S2")],  # C2 again, against what its re-search found
    ]
    report = await _report(cfg, fake, knowledge)
    assert [(c["n"], c["outcome"], c["ids"]) for c in report["claims"]] == [
        (1, "supported", ["S1"]), (2, "supported", ["S2"])]  # C3 is no claim: not reported, as before
    assert {i: (s["label"], s["kind"], s["literature"]) for i, s in report["sources"].items()} == {
        "S1": ("Ethanol", "text", False), "S2": ("Benzene", "text", False)}
    first, second = report["judge_calls"]
    for call, body in ((first, fake.bodies[2]), (second, fake.bodies[3])):  # exactly what the call was sent
        user = body["messages"][1]["content"]
        assert all(f"[{i}] {report['sources'][i]['label']}\n{report['sources'][i]['passage']}" in user
                   for i in call["passages"])
        assert user.endswith("\n".join(f"C{c['n']}: {c['text']}" for c in call["claims"]))
    assert (first["stage"], first["passages"], [c["n"] for c in first["claims"]]) == ("judge", ["S1"], [1, 2, 3])
    assert first["claims"][2]["text"] == "Let me know more." and first["reply"].endswith("C3: no_claim")
    assert (second["stage"], second["passages"], second["claims"], second["reply"]) == (
        "research_judge", ["S2"], [{"n": 2, "text": "Benzene boils at 80.1 °C."}], "C2: supports S2")


@pytest.mark.anyio
async def test_report_lists_a_failed_judge_call_and_no_call_without_a_claim_stage(cfg, fake, knowledge):
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a colorless liquid [S1].")], CONNECT_ERROR, CONNECT_ERROR]
    report = await _report(cfg, fake, knowledge)
    assert [(c["stage"], c["passages"], c["reply"]) for c in report["judge_calls"]] == [
        ("judge", ["S1"], ""), ("research_judge", ["S1"], "")]
    cfg.verifier.record_check = cfg.verifier.claim_judge = False
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a colorless liquid [S1].")]]
    report = await _report(cfg, fake, knowledge)
    assert list(report["sources"]) == ["S1"] and report["judge_calls"] == [] and report["claims"] == []


def test_report_not_on_the_wire(client, fake):
    fake.scripts = [[content("Benzene boils at 80.1 °C.")], [content("C1: supports S1")]]
    r = chat(client)
    assert "verification" not in r.text.replace("Verification", "")
    body = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "q"}]}).json()
    assert "verification" not in body["choices"][0]["message"]



class _Rec:
    def __init__(self, name):
        self.name = name

    def label(self):
        return self.name


@pytest.mark.anyio
async def test_judge_leaves_out_passages_that_do_not_fit(cfg, fake, knowledge):
    v = Verifier(cfg, fake.client(cfg.model_backend), knowledge)
    claims = split_claims("Ethanol is a liquid [S1]. It boils at 78 degrees [S2].")
    passages = [Source(f"S{i}", "text", _Rec(f"P{i}"), "y" * 2000) for i in (1, 2, 3)]
    nl = chr(10)
    bare = f"Question: q{nl}{nl}Passages:{nl}{nl}{nl}Claims:{nl}" + nl.join(f"C{c.n}: x" for c in claims)
    v.budget = estimate_tokens([{"role": "system", "content": cfg.verifier.judge_prompt},
                                {"role": "user", "content": bare}], cfg.model_backend.chars_per_token) + 1500
    fake.scripts = [[content("C1: supports S1" + nl + "C2: supports S2")]]
    calls = []
    lines = "".join([item["reasoning_content"] async for item in v._judge("q", claims, passages, calls)])
    user = fake.bodies[0]["messages"][1]["content"]
    assert "[S1] P1" in user and "[S2] P2" not in user and "[S3] P3" not in user
    assert calls[0]["passages"] == ["S1"]  # the report lists what was shown, not what was left out
    assert "S3 left out of the judge call" in lines and "S2 left out of the judge call" in lines
    assert estimate_tokens(fake.bodies[0]["messages"], cfg.model_backend.chars_per_token) <= v.budget
    assert (claims[0].outcome, claims[1].outcome) == (SUPPORTED, "")  # S2 was not given: not supported


# --- strict support: a support quotes the passage (verifier.support_quotes) -----------------------------

ISOTOPE = ("Technetium-99m\nTechnetium-99m is a metastable nuclear isomer. Its half-life is 6.0066 hours,"
           " and it emits gamma rays.")
IODINE = "Iodine-131\nIt has a radioactive decay half-life of about eight days."


def test_parse_quoted_verdicts():
    reply = ('C1: supports S1 | "its half-life is 6.0066 hours"\n**C2** - partly S2 | "about eight days"\n'
             "C3: contradicts S2 | Ethanol boils at 78.23 °C.\nC4: not_stated\nC5: not_found\nC6: no_claim\n"
             'C7: supports S9 | "words"\nC8: not_said\nC9: supports S9\nC10: contradicts S9 | Other text.\nnoise')
    v = parse_verdicts(reply, {"S1", "S2"}, quotes=True)
    assert v[1] == ("supports", ["S1"], '"its half-life is 6.0066 hours"')
    assert v[2] == ("partly", ["S2"], '"about eight days"')
    assert v[3] == ("contradicts", ["S2"], "Ethanol boils at 78.23 °C.")
    assert [v[n][0] for n in (4, 5, 6)] == ["not_stated", "not_found", "no_claim"]
    assert v[7] == ("supports", [], '"words"')  # a passage that was not given: the quote will say which one it is
    assert v[9][0] == v[10][0] == "not_stated" and 8 not in v  # no passage and no quote; no verdict of this prompt


def test_parse_verdicts_with_the_evidence_first():
    reply = "\n".join([
        'C1: S1 "its half-life is 6.0066 hours" -> supports', "**C2**: S2 “about eight days” => partly",
        'C3: S2 "boils at 78.23 °C" -> contradicts | Ethanol boils at 78.23 °C.',
        'C4: S1 "A -> B is slow" -> not_stated', "C5: none -> not_found", "C6: none → no_claim",
        'C7: S9 "words" -> supports', "C8: S1 the half-life is short -> supports", "C9: none -> supports",
        'C10: supports S2 | "about eight days"', 'C11: S1, S2 "words of either" -> partly',
        "C12: S9 -> contradicts | Other text."])
    v = parse_verdicts(reply, {"S1", "S2"}, quotes=True)
    assert v[1] == ("supports", ["S1"], '"its half-life is 6.0066 hours"')
    assert v[2] == ("partly", ["S2"], "“about eight days”")
    assert v[3] == ("contradicts", ["S2"], "Ethanol boils at 78.23 °C.")
    assert [v[n][0] for n in (4, 5, 6)] == ["not_stated", "not_found", "no_claim"]
    assert v[7] == ("supports", [], '"words"')  # a passage that was not given: the quote will say which one it is
    assert v[9] == ("supports", [], "none") and v[12][0] == "not_stated"  # `none` is no quote of any passage
    assert v[8] == ("supports", ["S1"], "the half-life is short")  # no quote marks: the words after the ids
    assert v[10] == ("supports", ["S2"], '"about eight days"')  # the verdict first is read as before
    assert v[11] == ("partly", ["S1", "S2"], '"words of either"')
    assert list(parse_verdicts(reply, {"S1", "S2"})) == [10]  # the judge without quotes reads the verdict first only


def test_a_support_needs_its_quote_in_the_passage():
    claim = "The half-life is 6.0066 hours."
    assert quoted_support(claim, '"its half-life is 6.0066 hours"', ISOTOPE, 3) == ("supported", "")
    assert quoted_support(claim, '"it requires no medium"', ISOTOPE, 3) == ("not_stated", "quote not found")
    assert quoted_support(claim, '"6.0066 hours"', ISOTOPE, 3) == ("supported", "")  # short, but it holds a number
    assert quoted_support("It emits gamma rays.", '"gamma rays"', ISOTOPE, 3) == ("not_stated", "quote too short")
    assert quoted_support("It emits gamma rays.", '"gamma rays"', ISOTOPE, 2) == ("supported", "")
    assert quoted_support(claim, "", ISOTOPE, 3) == ("not_stated", "no quote")


def test_a_quote_without_a_number_of_the_claim_supports_a_part():
    claim = "About 29.9 MBq remains after 30 days."
    assert quoted_support(claim, '"a radioactive decay half-life of about eight days"', IODINE, 3) == (
        "partly", "29.9 and 30 not in the quote")
    assert quoted_support("Its half-life is 6.01 h.", '"Its half-life is 6.0066 hours"', ISOTOPE, 3)[0] == "supported"
    assert quoted_support("Its half-life is 6.1 h.", '"Its half-life is 6.0066 hours"', ISOTOPE, 3)[0] == "partly"


def test_a_number_of_the_claim_in_another_form_is_in_the_quote():
    coin = "Coin flipping\nFor a fair coin the probability of either heads or tails is 1/2."
    light = "Speed of light\nspeed of light in vacuum = 299 792 458 m s^-1 (exact)\nIt takes 8.3 minutes from the Sun."
    half, exact = "the probability of either heads or tails is 1/2", "speed of light in vacuum = 299 792 458 m s^-1"
    assert quoted_support("The probability of heads is 50%.", half, coin, 3) == ("supported", "")  # a share
    assert quoted_support("The probability of heads is 0.5.", half, coin, 3) == ("supported", "")
    assert quoted_support("The probability of heads is 40%.", half, coin, 3) == ("partly", "40 not in the quote")
    assert quoted_support("Light travels at about 299,792 km/s.", exact, light, 3) == ("supported", "")  # the unit's scale
    assert quoted_support("Light travels at about 299,792 m/s.", exact, light, 3)[0] == "partly"
    assert quoted_support("Light travels at about 299,792 kg.", exact, light, 3)[0] == "partly"  # another kind of unit
    assert quoted_support("Light takes 498 s from the Sun.", "It takes 8.3 minutes from the Sun", light, 3)[0] == "supported"
    assert quoted_support("Light takes 600 s from the Sun.", "It takes 8.3 minutes from the Sun", light, 3)[0] == "partly"


def test_a_quote_is_read_like_a_quotation():
    passage = "Water\nWater (H₂O) is  a polar *inorganic* compound.\nMolar mass: 18.015 g·mol⁻¹"
    for quote in ('"WATER (H2O) IS A POLAR"', '“Water (H₂O) is a polar inorganic compound”', "is a  polar\ninorganic",
                  "**Water** (H2O) is a polar.", "Water ... is a polar … compound"):  # dots: words left out
        assert quoted_support("Water is polar.", quote, passage, 3) == ("supported", ""), quote
    assert quoted_support("Its molar mass is 18.015 g/mol.", "Molar mass: 18.015 g·mol-1", passage, 3)[0] == "supported"
    assert quoted_support("Water is polar.", "is a polar inorgan", passage, 3)[1] == "quote not found"  # a cut word
    assert quoted_support("Water is polar.", "is a polar organic compound", passage, 3)[1] == "quote not found"
    assert quoted_support("Water is polar.", "compound ... Water is a polar", passage, 3)[1] == "quote not found"  # order
    unseen = "Iron\nMelting point: 1811 K ​(1538 °C, ​2800 °F)"  # zero-width spaces, as the store has them
    assert quoted_support("Iron melts at 1538 °C.", "Melting point: 1811 K (1538 °C, 2800 °F)", unseen, 3) == ("supported", "")


def test_a_formula_written_plainly_is_found_in_its_markup():
    period = ("Period and frequency\nThe time for one oscillation is the period \\(T\\)."
              " The number per unit time is \\(f\\).")
    claim = "T is the period, the time for one oscillation."
    for quote in ("The time for one oscillation is the period T", "The time for one oscillation is the period $T$",
                  "the period \\(T\\). The number per unit time is f"):  # plainly, with other marks, past a full stop
        assert quoted_support(claim, quote, period, 3) == ("supported", ""), quote
    cell = ("Terminal voltage\nThe terminal potential difference is less than the emf of the cell.\n"
            "$V= \\mathcal E - IR \\Rightarrow VI = \\mathcal E I - I^2R$\nThus\n$$V = R_L\\cdot I = E - r\\cdot I $$")
    claim = "The terminal voltage is V = E - I·R."
    for quote in ("less than the emf of the cell. V= \\mathcal E - IR", "V=\\mathcal E-IR",  # a line break; the spacing
                  "less than the emf ... Thus V = R_L\\cdot I = E - r\\cdot I"):
        assert quoted_support(claim, quote, cell, 3) == ("supported", ""), quote
    for changed in ("V= \\mathcal E + IR", "V= \\mathcal E - I", "V= \\mathcal E IR"):  # a sign, a cut symbol, no sign
        quote = f"less than the emf of the cell. {changed}"
        assert quoted_support(claim, quote, cell, 3) == ("not_stated", "quote not found"), changed


def test_a_typeset_formula_may_be_left_out_of_a_quote():
    ohm = ("Ohm's law\nOhm's law states that the electric current {\\displaystyle I} through a conductor between two"
           " points is directly proportional to the voltage {\\displaystyle V} across the two points. Introducing the"
           " resistance one arrives at {\\displaystyle V=IR} , where I is the current.")
    claim = "The current through a conductor is proportional to the voltage across it."
    words = "the electric current through a conductor between two points is directly proportional to the voltage across"
    assert quoted_support(claim, words, ohm, 3, 0.0, "Ohm's law") == ("supported", "")
    plainly = words.replace("current", "current I").replace("voltage", "voltage V")
    assert quoted_support(claim, plainly, ohm, 3, 0.0, "Ohm's law") == ("supported", "")
    law = "one arrives at V=IR, where I is the current"  # a formula quoted without its wrapper
    assert quoted_support("Ohm's law reads V = I·R.", law, ohm, 3) == ("supported", "")
    assert quoted_support(claim, "the electric current through a conductor is directly proportional", ohm, 3) == (
        "not_stated", "quote not found")  # words left out, not a formula
    assert quoted_support("Ohm's law reads V = I.", law.replace("IR", "I"), ohm, 3) == (
        "not_stated", "quote not found")  # a part of a formula left out
    # The other checks read the words the judge copied: a number in a formula it left out is not in the quote.
    case = ("Thermal resistance\nThe junction-to-case resistance {\\displaystyle R_{\\theta }=1.5} kelvin per watt"
            " is small.")
    assert quoted_support("The junction-to-case resistance is 1.5 K/W.",
                          "The junction-to-case resistance kelvin per watt is small", case, 3) == (
        "partly", "1.5 not in the quote")


def test_a_degree_in_a_compound_unit_is_a_kelvin():
    passage = "Aluminium\nSpecific heat capacity: 896.894 J/(kg·K)\nThe furnace warms the sample by 300 K per hour."
    heat, rate = "Specific heat capacity: 896.894 J/(kg·K)", "The furnace warms the sample by 300 K per hour"
    assert quoted_support("Its specific heat capacity is about 0.897 J/(g·°C).", heat, passage, 3) == ("supported", "")
    assert quoted_support("Its specific heat capacity is about 0.874 J/(g·°C).", heat, passage, 3) == (
        "partly", "0.874 not in the quote")
    assert quoted_support("The sample warms by 5 °C per minute.", rate, passage, 3) == ("supported", "")
    assert quoted_support("The sample warms by 6 °C per minute.", rate, passage, 3)[0] == "partly"


def test_a_number_of_the_subjects_name_is_stated_by_the_title():
    title, line = "Apollo 11", "They spent 21 hours, 36 minutes on the lunar surface"
    passage = f"{title}\nApollo 11 was the first crewed landing on the Moon, in 1969.\n{line}."
    named = "The Apollo 11 crew spent 21 hours on the lunar surface."
    assert quoted_support(named, line, passage, 3, 0.0, title) == ("supported", "")
    assert quoted_support(named, line, passage, 3) == ("partly", "11 not in the quote")  # no title given: as before
    for claim, lacks in (("After 11 orbits the crew spent 21 hours on the lunar surface.", "11"),  # not the name
                         ("The Apollo 12 crew spent 21 hours on the lunar surface.", "12"),  # another name
                         ("The Apollo 11 crew of 1969 spent 21 hours on the lunar surface.", "1969")):
        assert quoted_support(claim, line, passage, 3, 0.0, title) == ("partly", f"{lacks} not in the quote"), claim
    assert quoted_support("Apollo 11 is a good name for the project.", line, passage, 3, 0.0, title) == (
        "not_stated", "the quote shares no word with the claim")  # the name does not make a quote bear on the claim


def test_a_quote_shares_more_than_the_title_of_its_passage_with_the_claim():
    passage = "Quartz\nQuartz is a hard, crystalline mineral composed of silica.\nMohs hardness: 7"
    quote = "Quartz is a hard, crystalline mineral composed of silica"
    use = "Quartz is the right choice for the window of this sensor."  # what to do with it, not what the page states
    assert quoted_support(use, quote, passage, 3, 0.0, "Quartz") == (
        "not_stated", "the quote shares only its passage's title with the claim")
    assert quoted_support("Quartz is a hard mineral.", quote, passage, 3, 0.0, "Quartz") == ("supported", "")
    assert quoted_support("Quartz crystals are made of silica.", quote, passage, 3, 0.0, "Quartz") == ("supported", "")
    assert quoted_support("Its Mohs hardness is 7.", "Mohs hardness: 7", passage, 3, 0.0, "Quartz")[0] == "supported"
    assert quoted_support(use, quote, passage, 3)[0] == "supported"  # no title given: one shared word, as before


def test_a_quote_bears_on_its_claim():
    passage = "Benzoic acid\nBenzoic acid is a white solid.\nMelting point: 122 °C (252 °F; 395 K)\nOther names: E210"
    line = "Melting point: 122 °C (252 °F; 395 K)"
    assert quoted_support("Benzoic acid melts at 122 °C.", line, passage, 3) == ("supported", "")
    assert quoted_support("Let the solution cool slowly in an ice bath.", line, passage, 3) == (
        "not_stated", "the quote shares no word with the claim")
    # A floor, not a proof: one shared word passes, and so does a claim in another script. The judge decides those.
    assert quoted_support("It has a melting point near the boiling point of water.", line, passage, 3)[0] == "supported"
    assert quoted_support("Охладите раствор на ледяной бане.", line, passage, 3)[0] == "supported"
    assert quoted_support("The acid is a food additive.", "Other names: E210", passage, 3) == (
        "not_stated", "the quote shares no word with the claim")  # three words, none of the claim's
    assert quoted_support("The acid is a food additive.", "E210", passage, 3) == ("not_stated", "quote too short")
    assert quoted_support("Its number is E210.", "E210", passage, 3) == ("not_stated", "quote too short")
    assert quoted_support("It melts at 122 °C.", "122 °C", passage, 3) == ("supported", "")  # the claim's number


def test_a_decimal_comma_of_the_claim_is_a_decimal_point():
    passage = "Water\nMolar mass: 18.015 g/mol. Density: 0.99705 g/mL at 25 °C."
    mass, density = "Molar mass: 18.015 g/mol", "Density: 0.99705 g/mL at 25 °C"
    assert quoted_support("Молярная масса воды равна 18,015 г/моль.", mass, passage, 3)[0] == "supported"
    assert quoted_support("Молярная масса воды равна 18,02 г/моль.", mass, passage, 3)[0] == "supported"
    assert quoted_support("Плотность воды 0,99705 г/мл при 25 °C.", density, passage, 3)[0] == "supported"
    assert quoted_support("Молярная масса воды равна 18,15 г/моль.", mass, passage, 3) == (
        "partly", "18,15 not in the quote")
    assert quoted_support("It weighs 1,900 g.", "a mass of 1900 g", "X\nIt has a mass of 1900 g.", 3)[0] == "supported"


def test_quote_share_is_a_measurement_setting():
    passage = "Time\nTime is the continued sequence of existence and events."
    claim, quote = "Sort the intervals by their start time.", "Time is the continued sequence of existence"
    assert quoted_support(claim, quote, passage, 3, 0.0) == ("supported", "")
    assert quoted_support(claim, quote, passage, 3, 0.5) == (
        "not_stated", "the quote holds under 0.5 of the claim's words")
    assert quoted_support("Time is a sequence of events.", quote, passage, 3, 0.5)[0] == "supported"
    russian = "Время есть последовательность событий."  # another script than the quote: the share is not asked
    assert quoted_support(russian, quote, passage, 3, 0.5)[0] == "supported"


def test_claims_carry_their_subject():
    draft = "The proton-to-electron mass ratio is 1836.15. This is a recommended value."
    first, second = split_claims(draft, context=160)
    assert (first.context, second.context) == ("", "after: The proton-to-electron mass ratio is 1836.15.")
    assert [c.context for c in split_claims(draft)] == ["", ""]  # only when asked for
    draft = ("## 2. Procedure\nWeigh 2.0 g of the acid.\n\n**Step 2: heating**\n- Heat the flask to 80 °C [S1]."
             " Keep it there for ten minutes.\n\n```\n# not a heading\n```\n## Notes\nThe product is white.")
    assert [c.context for c in split_claims(draft, context=160)] == [
        "under: 2. Procedure", "under: 2. Procedure; after: Weigh 2.0 g of the acid.", "under: Step 2: heating",
        "under: Step 2: heating; after: Heat the flask to 80 °C.", "under: Notes"]
    assert split_claims(draft, context=6)[3].context == "under: Step 2; after: Heat t"
    assert [(c.n, c.text) for c in split_claims(draft, context=160)] == [(c.n, c.text) for c in split_claims(draft)]


async def _run(cfg, fake, knowledge, question="What is ethanol?"):
    """(the report, the reasoning, the answer) of one request through the agent."""
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(
        [{"role": "user", "content": question}])]
    return (next(i["verification"] for i in items if "verification" in i),
            "".join(i.get("reasoning_content", "") for i in items), "".join(i.get("content", "") for i in items))


def _claims(report):
    return [(c["n"], c["outcome"], c["ids"], c["status"]) for c in report["claims"]]


@pytest.mark.anyio
async def test_quoted_supports_through_the_loop(cfg, fake, knowledge):
    cfg.verifier.support_quotes = True
    draft = ("Ethanol is a volatile, flammable, colorless liquid [S1]. It is also called ethyl alcohol [S1]."
             " It is a liquid that boils at 78 °C [S1]. It mixes with water [S1].")
    fake.scripts = [
        SEARCH_ETHANOL,
        [content(draft)],
        [content('C1: supports S7 | "It is a volatile, flammable, colorless liquid"\n'  # S7 was not shown: the quote says S1
                 'C2: supports S1 | "it requires no medium"\n'
                 'C3: supports S1 | "It is a volatile, flammable, colorless liquid"')],  # no line for C4
        [content("C2: not_found\nC3: not_found\nC4: not_found")],  # after the re-searches: nothing more
    ]
    report, steps, answer = await _run(cfg, fake, knowledge)
    assert fake.bodies[2]["messages"][0] == {"role": "system", "content": cfg.verifier.support_prompt}
    assert _claims(report) == [(1, "supported", ["S1"], "supported"), (2, "unverified", [], "not_stated"),
                               (3, "unverified", [], "partly"), (4, "unverified", [], "not_found")]
    assert report["counts"] == {"supported": 1, "unverified": 3, "corrected": 0, "removed": 0}
    assert report["statuses"] == {"supported": 1, "partly": 1, "contradicted": 0, "not_stated": 1, "not_found": 1,
                                  "not_checked": 0}
    assert 'C1 judge: supports | "It is a volatile, flammable, colorless liquid", the quote is in S1\n' in steps
    assert 'C2 judge: supports S1 | "it requires no medium", quote not found in S1: not_stated' in steps
    assert "liquid\", 78 not in the quote: partly" in steps and "C4 judge: no verdict" in steps
    assert answer == draft.replace(" [S1]", "")  # the text follows the outcome, as before


@pytest.mark.anyio
async def test_a_quote_that_shares_only_its_title_with_the_claim_through_the_loop(cfg, fake, knowledge):
    cfg.verifier.support_quotes, cfg.verifier.max_research = True, 0
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol works well for this cleaning step [S1].")],
        [content('C1: S1 "Ethanol (also called ethyl alcohol) is an organic compound" -> supports')],
    ]
    report, steps, _ = await _run(cfg, fake, knowledge)
    assert _claims(report) == [(1, "unverified", [], "not_stated")]  # the page says what it is, not what it is good for
    assert "the quote shares only its passage's title with the claim: not_stated" in steps


@pytest.mark.anyio
async def test_a_reply_cut_at_the_token_limit_loses_only_its_own_lines(cfg, fake, knowledge):
    cfg.verifier.support_quotes, cfg.verifier.max_research = True, 0
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is a volatile, flammable, colorless liquid [S1]. Ethanol is an organic compound [S1]."
                 " It is also called ethyl alcohol [S1].")],
        [content('C1: supports S1 | "It is a volatile, flammable, colorless liquid"\n'
                 'C2: supports S1 | "Ethanol (also called ethyl alcohol) is an organic compo'), finish("length")],
    ]
    report, steps, _ = await _run(cfg, fake, knowledge)
    # The unfinished last line is not read at all (before model-readiness: read, its cut quote not found, not_stated).
    assert _claims(report) == [(1, "supported", ["S1"], "supported"), (2, "unverified", [], "not_checked"),
                               (3, "unverified", [], "not_checked")]  # no whole line, no verdict
    assert "judge reply cut at its token limit: its unfinished last line is not read" in steps
    assert "C2 judge: no verdict" in steps and "C3 judge: no verdict" in steps and "quote not found" not in steps


@pytest.mark.anyio
async def test_a_cut_judge_reply_keeps_its_whole_lines_and_drops_the_unfinished_one(cfg, fake, knowledge):
    """Every whole line of a reply that ended at its max_tokens counts as in any reply, a correction too (C2); the
    last line may stop mid-correction and is never read (C3 `Ethanol is`, which as a correction would replace the
    claim, the minimal-edit check being off)."""
    cfg.verifier.judge_minimal_edits, cfg.verifier.max_research = False, 0
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is a volatile, flammable, colorless liquid [S1]. It is blue [S1]. It is green [S1].")],
        [content("C1: supports S1\nC2: contradicts S1 | Ethanol is colorless.\nC3: contradicts S1 | Ethanol is"),
         finish("length")],
    ]
    report, steps, answer = await _run(cfg, fake, knowledge)
    assert answer == "Ethanol is a volatile, flammable, colorless liquid. Ethanol is colorless. It is green."
    assert [(c["n"], c["outcome"]) for c in report["claims"]] == [(1, "supported"), (2, "corrected"), (3, "unverified")]
    assert "its unfinished last line is not read" in steps and "C3 judge: not_said" in steps


@pytest.mark.anyio
async def test_looked_and_not_found_or_not_looked(cfg, fake, knowledge):
    cfg.verifier.support_quotes, cfg.verifier.max_research = True, 2
    fake.scripts = [
        [content("Benzene boils at 80.1 °C in a vacuum. Zorblax quivers sharply. Glimmerstone hums loudly.")],
        [content("C1: not_stated")],  # C1 against what its re-search found; the re-search of C2 found nothing
    ]
    report, steps, _ = await _run(cfg, fake, knowledge)
    assert _claims(report) == [(1, "unverified", [], "not_stated"), (2, "unverified", [], "not_found"),
                               (3, "unverified", [], "not_checked")]
    assert [c["note"] for c in report["claims"]] == ["judge: not_stated", "not supported after re-search",
                                                     "not supported; no re-search left"]
    assert len(fake.requests) == 2 and steps.count("re-search C") == 2


@pytest.mark.anyio
async def test_status_of_claims_settled_in_code_and_of_computations(cfg, fake, knowledge):
    cfg.verifier.support_quotes = True
    fake.scripts = [
        [tool_call("lookup_compound", '{"query": "caffeine"}', call_id="c1"), finish("tool_calls")],
        [content("The molar mass of caffeine is 194.19 g/mol [S1]. So 2 mol weigh 2 × 194.19 = 388.38 g.")],
    ]
    report, _, _ = await _run(cfg, fake, knowledge)
    assert _claims(report) == [(1, "supported", ["S1"], "supported"), (2, "unverified", [], "not_checked")]
    assert len(fake.requests) == 2  # no judge call


@pytest.mark.anyio
async def test_contradiction_and_partly_from_the_judge(cfg, fake, knowledge):
    cfg.verifier.support_quotes = True
    fake.scripts = [
        SEARCH_ETHANOL,
        [content("Ethanol is blue [S1]. Ethanol is a volatile liquid that boils easily [S1]. It is sweet [S1]."
                 " Let me know more.")],
        [content('C1: contradicts S1 | Ethanol is colorless.\nC2: partly S1 | "It is a volatile, flammable, colorless'
                 ' liquid"\nC3: contradicts S1\nC4: no_claim')],
        [content("C2: not_found\nC3: not_found")],
    ]
    report, steps, answer = await _run(cfg, fake, knowledge)
    assert _claims(report) == [(1, "corrected", ["S1"], "contradicted"), (2, "unverified", [], "partly"),
                               (3, "unverified", [], "not_stated")]  # C4 is no claim: not reported, as before
    assert report["claims"][2]["note"] == "judge: contradicts S1, no correction: kept"
    assert answer.startswith("Ethanol is colorless. Ethanol is a volatile liquid that boils easily.")


@pytest.mark.anyio
async def test_claims_are_sent_with_their_subject(cfg, fake, knowledge):
    draft = "Ethanol is a colorless liquid [S1]. This is a common solvent."
    lines = "C1: supports S1 | \"colorless liquid\"\nC2: not_stated"
    fake.scripts = [SEARCH_ETHANOL, [content(draft)], [content("C1: supports S1\nC2: no_claim")]]
    await _run(cfg, fake, knowledge)
    assert fake.bodies[2]["messages"][1]["content"].endswith("C1: Ethanol is a colorless liquid.\nC2: This is a common solvent.")
    cfg.verifier.support_quotes, cfg.verifier.quote_min_words = True, 2
    fake.requests.clear()
    fake.scripts = [SEARCH_ETHANOL, [content(draft)], [content(lines)], [content("C2: not_found")]]
    report, _, _ = await _run(cfg, fake, knowledge)
    assert fake.bodies[2]["messages"][1]["content"].endswith(
        "C1: Ethanol is a colorless liquid.\nC2 [after: Ethanol is a colorless liquid.]: This is a common solvent.")
    assert report["judge_calls"][0]["claims"] == [
        {"n": 1, "text": "Ethanol is a colorless liquid."},
        {"n": 2, "text": "This is a common solvent.", "context": "after: Ethanol is a colorless liquid."}]
    cfg.verifier.context_chars = 0
    fake.requests.clear()
    fake.scripts = [SEARCH_ETHANOL, [content(draft)], [content(lines)], [content("C2: not_found")]]
    await _run(cfg, fake, knowledge)
    assert fake.bodies[2]["messages"][1]["content"].endswith("C2: This is a common solvent.")


TWELVE = " ".join(f"Ethanol has property number {i} [S1]." for i in range(1, 13))


@pytest.mark.anyio
async def test_judge_calls_of_a_bounded_size(cfg, fake, knowledge):
    cfg.verifier.judge_batch = 5
    replies = [[content("\n".join(f"C{n}: supports S1" for n in batch))] for batch in ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12))]
    fake.scripts = [SEARCH_ETHANOL, [content(TWELVE)], *replies]
    report, _, _ = await _run(cfg, fake, knowledge)
    assert [(c["stage"], [x["n"] for x in c["claims"]], c["passages"]) for c in report["judge_calls"]] == [
        ("judge", [1, 2, 3, 4, 5], ["S1"]), ("judge", [6, 7, 8, 9, 10], ["S1"]), ("judge", [11, 12], ["S1"])]
    assert report["counts"]["supported"] == 12 and len(fake.requests) == 5
    for body, batch in zip(fake.bodies[2:], ("C1: ", "C6: ", "C11: ")):  # every call: the passages, its own claims
        user = body["messages"][1]["content"]
        assert "[S1] Ethanol\n" in user and user.split("\n\nClaims:\n")[1].startswith(batch)


@pytest.mark.anyio
async def test_a_failed_judge_call_leaves_only_its_own_claims_unrated(cfg, fake, knowledge):
    cfg.verifier.judge_batch, cfg.verifier.max_research = 5, 0
    fake.scripts = [SEARCH_ETHANOL, [content(TWELVE)],
                    [content("\n".join(f"C{n}: supports S1" for n in range(1, 6)))], CONNECT_ERROR,
                    [content("C11: supports S1\nC12: supports S1")]]
    report, steps, _ = await _run(cfg, fake, knowledge)
    assert [c["outcome"] for c in report["claims"]] == ["supported"] * 5 + ["unverified"] * 5 + ["supported"] * 2
    assert [c["reply"] == "" for c in report["judge_calls"]] == [False, True, False] and "judge failed" in steps
    assert "status" not in report["claims"][0] and "statuses" not in report  # only with support_quotes


# --- the evidence in hand (verifier.judge_all_sources, verifier.research_values_first) ------------------------


def _judged(report):
    return [(c["stage"], [x["n"] for x in c["claims"]], c["passages"]) for c in report["judge_calls"]]


@pytest.mark.anyio
@pytest.mark.parametrize("on", [False, True])
async def test_a_draft_without_markers_meets_the_sources_in_hand(cfg, fake, knowledge, on):
    cfg.verifier.judge_all_sources, cfg.verifier.max_research = on, 0
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a volatile, flammable, colorless liquid.")],
                    [content("C1: supports S1")]]
    report, _, _ = await _run(cfg, fake, knowledge)
    claim = report["claims"][0]
    if on:  # the lookup returned S1: the claim meets it although the draft names no source
        assert (claim["outcome"], claim["ids"]) == ("supported", ["S1"]) and _judged(report) == [("judge", [1], ["S1"])]
    else:  # no marker, no first call, as before
        assert claim["outcome"] == "unverified" and _judged(report) == [] and len(fake.requests) == 2


@pytest.mark.anyio
async def test_no_lookups_no_first_call(cfg, fake, knowledge):
    cfg.verifier.judge_all_sources, cfg.verifier.max_research = True, 0
    fake.scripts = [[content("Zorblax quivers sharply.")]]
    report, _, _ = await _run(cfg, fake, knowledge)
    assert _judged(report) == [] and report["claims"][0]["outcome"] == "unverified"


def _pool(*pairs):
    sources = Sources()
    for title, text in pairs:
        sources.add("text", article(title, ""), f"{title}: {text}")
    return sources.items


METALS = (("Copper", "Copper is a ductile metal that conducts heat."), ("Zinc", "Zinc is a brittle metal."),
          ("Glass", "Glass is an amorphous solid."), ("Opera", "An opera is a staged drama in 2 or 3 acts."),
          ("Brass", "Brass is an alloy of copper and zinc, 2 to 1 by mass."))


def test_passages_chosen_for_a_judge_call(cfg):
    cfg.verifier.judge_passages = 2
    v, pool = Verifier(cfg, None, None), _pool(*METALS)
    claims = split_claims("Brass is an alloy of copper and zinc. It is poured at 900 °C [S3]. There are 2 kinds.")
    # the cited source, then the two that hold most of the claims' words; ties in the order of the lookups
    cited = {c.n: c.cites for c in claims}
    assert [s.id for s in v._shown(claims, pool, pool, cited)] == ["S3", "S5", "S1"]
    cfg.verifier.judge_passages = 9  # a source with none of the words is never shown: the 2 they share is no word
    assert [s.id for s in v._shown(claims, pool, pool, cited)] == ["S3", "S5", "S1", "S2"]
    assert v._shown(split_claims("The libretto was sung in Italian."), pool, pool, {}) == []  # nothing to read: no call


def test_passages_for_claims_in_another_script(cfg):
    cfg.verifier.judge_passages = 2
    v, pool = Verifier(cfg, None, None), _pool(*METALS)
    russian = split_claims("Латунь — это сплав меди и цинка. Её льют при 900 °C.", any_script=True)
    assert [s.id for s in v._shown(russian, pool, pool, {})] == ["S1", "S2"]  # no word to compare: the lookups' order
    named = split_claims("Латунь (brass) — это сплав меди и цинка.", any_script=True)
    assert [s.id for s in v._shown(named, pool, pool, {})] == ["S5", "S1"]  # a Latin-script word in common goes first


def test_the_second_call_shows_what_is_new(cfg):
    v, pool = Verifier(cfg, None, None), _pool(*METALS)
    claims = split_claims("Brass is an alloy of copper and zinc. It is poured at 900 °C [S3].")
    new = {2: ["S4"], 7: ["S1"]}  # the re-search of the second claim found S4; S1 is for a claim of another call
    assert [s.id for s in v._shown(claims, pool, [], new)] == ["S4"]  # not S3 again, which the first call showed it


@pytest.mark.anyio
@pytest.mark.parametrize("on", [False, True])
async def test_a_claim_is_not_judged_twice_against_the_same_source(cfg, fake, knowledge, on):
    cfg.verifier.judge_all_sources = on
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol quivers like zorblax [S1].")],
                    [content("C1: not_said")], [content("C1: not_said")]]
    report, steps, _ = await _run(cfg, fake, knowledge)
    assert "[re-search C1]" in steps and report["claims"][0]["outcome"] == "unverified"
    # its re-search finds nothing new: with the switch the first call was all there is to read
    assert [stage for stage, _, _ in _judged(report)] == (["judge"] if on else ["judge", "research_judge"])


@pytest.mark.anyio
async def test_a_claim_without_a_verdict_is_judged_after_its_re_search(cfg, fake, knowledge):
    cfg.verifier.judge_all_sources, cfg.verifier.support_quotes = True, True
    fake.scripts = [SEARCH_ETHANOL,
                    [content("Ethanol is a volatile, flammable, colorless liquid. Ethanol is an organic compound.")],
                    [content('C1: S1 "It is a volatile, flammable, colorless liquid" -> supports')],  # no line for C2
                    [content('C2: S1 "Ethanol (also called ethyl alcohol) is an organic compound" -> supports')]]
    report, _, _ = await _run(cfg, fake, knowledge)
    # the first reply did not rate C2, so S1 is still unread for it: its re-search finds S1 and it is judged on it
    assert _judged(report) == [("judge", [1, 2], ["S1"]), ("research_judge", [2], ["S1"])]
    assert [c["outcome"] for c in report["claims"]] == ["supported", "supported"]


@pytest.mark.anyio
@pytest.mark.parametrize("first, searched", [(False, "C1"), (True, "C2")])
async def test_values_go_first_in_the_re_search(cfg, fake, knowledge, first, searched):
    cfg.verifier.research_values_first, cfg.verifier.max_research = first, 1
    fake.scripts = [[content("Zorblax quivers sharply. Heat the glimmerstone to 85 °C for 15 minutes.")],
                    [content("C1: not_said\nC2: not_said")]]
    report, steps, _ = await _run(cfg, fake, knowledge)
    assert f"[re-search {searched}]" in steps and steps.count("[re-search C") == 1
    assert [c["outcome"] for c in report["claims"]] == ["unverified", "unverified"]


# --- consistency review -------------------------------------------------------------------------------

DRAFT = "The theoretical yield is 23.75 g, so 23.4 g is a 98.6 % yield.\n\n| Check | Result |\n|---|---|\n| Yield | 85 % (consistent) |"
REVIEW = ("OLD: 85 % (consistent)\nNEW: 98.6 % (implausibly high)\nCONFLICT: so 23.4 g is a 98.6 % yield\n"
          "WHY: the calculation above gives 98.6 %")


@pytest.fixture
def reviewing(cfg, fake, knowledge):
    """A plain-answer client with the consistency review on; the draft cites nothing, so the only judge
    call is the re-search one, answered not_said."""
    cfg.verifier.consistency_check = True
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        yield c


def test_parse_fixes():
    assert parse_fixes("OK") == []
    assert parse_fixes('**OLD:** "a | b"\n**NEW**: c\nWHY: d\nOLD: lone') == [{"old": "a | b", "new": "c", "why": "d"}]
    assert parse_fixes("OLD: a\nNEW: b\n**CONFLICT:** `c = 2`\nWHY: d") == [
        {"old": "a", "new": "b", "why": "d", "conflict": "c = 2"}]


def test_conclusion_fixed(reviewing, fake, cfg):
    # `consistent` → `implausibly high` changes a verdict, but with the answer's own 98.6 %: it stands with the
    # verdict guard on (user case 1, D-032)
    assert cfg.verifier.consistency_keep_verdicts
    fake.chunks = [content("C1: not_said\nC2: not_said")]
    fake.scripts = [[content(DRAFT)], [content("C1: not_said\nC2: not_said")], [content(REVIEW)]]
    r = chat(reviewing, [{"role": "user", "content": "Check the report."}])
    assert answer(r).endswith("| Yield | 98.6 % (implausibly high) |")
    review = fake.bodies[-1]["messages"]
    assert review[0]["content"] == cfg.verifier.consistency_prompt
    assert review[1]["content"].startswith("Task:\nCheck the report.")
    assert "'85 % (consistent)' → '98.6 % (implausibly high)' (the calculation above gives 98.6 %)" in reasoning_text(r)


def test_only_reasoner_calls_carry_the_thinking_budget(reviewing, fake):
    fake.chunks = [content("C1: not_said\nC2: not_said")]
    fake.scripts = [[content(DRAFT)], [content("C1: not_said\nC2: not_said")], [content(REVIEW)]]
    chat(reviewing, [{"role": "user", "content": "Check the report."}])
    sent =["thinking_budget_tokens" in b for b in fake.bodies]
    assert len(sent) >= 3 and sent[0] and not any(sent[1:])  # the draft; the judge and review calls do not think


@pytest.mark.parametrize("old, why", [("98.6", "found 2 times"), ("90 % yield", "not in the answer")])
def test_ambiguous_or_invented_quote_skipped(reviewing, fake, old, why):
    fake.chunks = [content("C1: not_said\nC2: not_said")]
    draft = DRAFT.replace("85 %", "98.6 %")
    fake.scripts = [[content(draft)], [content("C1: not_said")], [content(f"OLD: {old}\nNEW: x")]]
    r = chat(reviewing)
    assert answer(r) == draft and f"skipped {old!r} ({why})" in reasoning_text(r)


@pytest.mark.anyio
async def test_nothing_to_fix_and_report(cfg, fake, knowledge):
    cfg.verifier.consistency_check = True
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(DRAFT)], [content("C1: not_said")], [content("OK")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": "q"}])]
    assert next(i["verification"] for i in items if "verification" in i)["consistency"] == []
    assert next(i["content"] for i in items if "content" in i) == DRAFT


def test_switched_off_makes_no_review_call(client, fake, cfg):
    fake.scripts = [[content("Benzene boils at 80.1 °C.")], [content("C1: supports S1")]]
    chat(client)
    assert len(fake.requests) == 2 and not cfg.verifier.consistency_check


def test_failed_review_leaves_the_answer(reviewing, fake):
    fake.scripts = [[content(DRAFT)], [content("C1: not_said")], CONNECT_ERROR]
    r = chat(reviewing)
    assert answer(r) == DRAFT and "Consistency review failed" in reasoning_text(r)


def test_review_skipped_when_too_long(cfg, fake, knowledge):
    cfg.verifier.consistency_check = True
    cfg.verifier.request["max_tokens"] = cfg.context_tokens - 50  # leaves no room for the answer under review
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(DRAFT)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert "Consistency review skipped" in reasoning_text(r) and answer(r) == DRAFT


# --- conservative review (c2): a fix must resolve a conflict inside the answer ----------------------------

REPORT = ("The payback is 5000 / 1200 = 4.17 years, and the gap is 96 °C − (−18 °C), about 120 °C.\n"
          "ΔT = 96 − (−18) ≈ 114 °C, so the statement is false.\n"
          "The mixture is heated gently.\n\n"
          "A1: 4.17\n"
          "A2: 120\n"
          "- **B:** True")


async def review(cfg, fake, knowledge, reply, text=REPORT, task="Task.", end=()):
    """The answer after the consistency review answered `reply` (then the chunks `end`), and the review's reasoning
    lines."""
    fake.scripts = [[content(reply), *end]]
    lines, result = [], None
    async for item in Verifier(cfg, fake.client(cfg.model_backend), knowledge)._consistency(task, text):
        if isinstance(item, tuple):
            result = item
        else:
            lines.append(item["reasoning_content"])
    return result[0], "".join(lines)


@pytest.mark.anyio
@pytest.mark.parametrize("old, new, conflict", [
    ("A2: 120", "A2: 114", "ΔT = 96 − (−18) ≈ 114 °C"),  # the value the other statement states
    ("A2: 120", "A2: 114", "96 °C − (−18 °C)"),  # ... or computes, recomputed in code
    ("A1: 4.17", "A1: 4.2", "5000 / 1200 = 4.17"),  # numbers compared with their rounding
    ("True", "False", "so the statement is false"),  # the verdict word the answer uses (on "- **B:** True")
    ("about 120 °C", "about 114 °C", "ΔT = 96 − (−18) ≈ 114 °C"),
])
async def test_review_fix_with_a_quoted_conflict_applied(cfg, fake, knowledge, old, new, conflict):
    cfg.verifier.consistency_keep_verdicts = False  # the quote rule, on verdicts too
    text, steps = await review(cfg, fake, knowledge, f"OLD: {old}\nNEW: {new}\nCONFLICT: {conflict}\nWHY: w")
    assert text == REPORT.replace(old, new) and f"{old!r} → {new!r} (w)" in steps


@pytest.mark.anyio
async def test_a_review_reply_cut_at_its_token_limit_fixes_nothing(cfg, fake, knowledge):
    """Its last fix may stop mid-line (`NEW: A2: 11`): a reply that ended at its max_tokens changes no text."""
    cfg.verifier.consistency_keep_verdicts = False
    reply = "OLD: A2: 120\nNEW: A2: 114\nCONFLICT: ΔT = 96 − (−18) ≈ 114 °C\nWHY: w"  # applied when not cut (above)
    text, steps = await review(cfg, fake, knowledge, reply, end=[finish("length")])
    assert text == REPORT and "Consistency review: reply cut at its token limit, no fix applied" in steps
    assert "→" not in steps


@pytest.mark.anyio
@pytest.mark.parametrize("old, new, conflict, why", [
    ("A2: 120", "A2: 114", None, "no conflicting passage quoted"),
    ("A1: 4.17", "A1: 3.65", "5000 / 1370 = 3.65", "conflicting passage not elsewhere in the answer"),  # its own sum
    ("about 120 °C", "about 114 °C", "about 120 °C", "conflicting passage not elsewhere in the answer"),
    ("A1: 4.17", "A1: 3.65", "The payback is 5000 / 1200 = 4.17 years", "3.65 is not stated in the quoted passage"),
    ("A2: 120", "A2: 110", "96 °C − (−18 °C)", "110 is not stated in the quoted passage"),
    ("True", "Not established", "so the statement is false",
     "answer line: not, established not in the quoted passage"),
    ("heated gently", "warmed slowly", "so the statement is false",
     "no value changed: warmed, slowly not in the quoted passage"),  # a rewording
    ("The mixture is heated gently.", "The mixture is heated.", "so the statement is false",
     "it adds nothing from the quoted passage"),
    ("A1: 4.17", "4.2", "5000 / 1200 = 4.17", "the answer line would lose its label"),
])
async def test_review_fix_without_a_conflict_skipped(cfg, fake, knowledge, old, new, conflict, why):
    cfg.verifier.consistency_keep_verdicts = False  # the quote rule, on verdicts too
    reply = f"OLD: {old}\nNEW: {new}\n" + (f"CONFLICT: {conflict}\n" if conflict else "") + "WHY: clarity"
    text, steps = await review(cfg, fake, knowledge, reply)
    assert text == REPORT and f"skipped {old!r} ({why})" in steps


@pytest.mark.anyio
async def test_review_quotes_switched_off(cfg, fake, knowledge):
    cfg.verifier.consistency_quotes = cfg.verifier.consistency_keep_verdicts = False
    text, _ = await review(cfg, fake, knowledge, "OLD: A1: 4.17\nNEW: A1: 3.65\nWHY: the sheet's formula")
    assert text == REPORT.replace("A1: 4.17", "A1: 3.65")


def test_verdict_tokens(cfg):
    words = cfg.verifier.verdict_words
    assert verdict_tokens("C3 is not verified; it isn’t correct, but INCORRECTLY so. Неверно.", words) == [
        "not", "verif", "isn't", "correct", "incorrect", "неверн"]
    assert verdict_tokens("Note: none of the 5 kg is right-hand, нельзя", words) == ["right"]  # whole-word negators
    assert verdict_tokens("about 120 °C", words) == []


# Verdict flips with a quote that passes the quote rules: only consistency_keep_verdicts keeps them out.
FLIPS = [
    ("The log shows 5 kg, so the statement is correct.\n\nC3 is incorrect.",  # free-form, EN
     "C3 is incorrect.", "C3 is correct.", "so the statement is correct"),
    ("Среднее 486,5 мг, значит утверждение верно.\n\nУтверждение 4 неверно.",  # free-form, RU
     "Утверждение 4 неверно", "Утверждение 4 верно", "значит утверждение верно"),
    ("No test record is given, so it is not verified.\n\nThe yield claim is verified.",  # a negator added
     "The yield claim is verified.", "The yield claim is not verified.", "so it is not verified"),
    ("| Claim | Verdict |\n|---|---|\n| C3 | incorrect |\n\nThe log shows 5 kg, so C3 is correct.",  # a table cell
     "| C3 | incorrect |", "| C3 | correct |", "so C3 is correct"),
    ("The log shows 5 kg, so the statement is true.\n\nA3: false",  # a labelled line
     "A3: false", "A3: true", "so the statement is true"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("text, old, new, conflict", FLIPS)
async def test_review_keeps_verdicts(cfg, fake, knowledge, text, old, new, conflict):
    assert cfg.verifier.consistency_keep_verdicts  # shipped default
    reply = f"OLD: {old}\nNEW: {new}\nCONFLICT: {conflict}\nWHY: w"
    kept, steps = await review(cfg, fake, knowledge, reply, text)
    assert kept == text and f"skipped {old!r} (verdict kept; conflict: {conflict!r})" in steps
    cfg.verifier.consistency_keep_verdicts = False  # off: the quote rules alone, which these fixes pass
    assert (await review(cfg, fake, knowledge, reply, text))[0] == text.replace(old, new)


@pytest.mark.anyio
async def test_review_verdict_change_needs_the_answers_own_number(cfg, fake, knowledge):
    text = "The theoretical yield is 23.75 g, so 23.4 g is a 98.6 % yield.\n\nYield: 85 % (consistent)"
    own = "OLD: 85 % (consistent)\nNEW: 98.6 % (implausibly high)\nCONFLICT: so 23.4 g is a 98.6 % yield\nWHY: w"
    assert (await review(cfg, fake, knowledge, own, text))[0].endswith("Yield: 98.6 % (implausibly high)")
    invented = "OLD: 85 % (consistent)\nNEW: 91 % (implausibly high)\nCONFLICT: so 23.4 g is a 98.6 % yield\nWHY: w"
    kept, steps = await review(cfg, fake, knowledge, invented, text)
    assert kept == text and "skipped '85 % (consistent)' (verdict kept" in steps


@pytest.mark.anyio
async def test_review_keeps_verdicts_names_the_reason_without_a_quote(cfg, fake, knowledge):
    _, steps = await review(cfg, fake, knowledge, "OLD: True\nNEW: False\nWHY: w")
    assert "skipped 'True' (verdict kept; conflict: 'w')" in steps


@pytest.mark.anyio
@pytest.mark.parametrize("text, old, new, conflict", [
    (REPORT, "A2: 120", "A2: 114", "ΔT = 96 − (−18) ≈ 114 °C"),  # a number on a labelled line
    (REPORT, "about 120 °C", "about 114 °C", "ΔT = 96 − (−18) ≈ 114 °C"),
    ("The batch weighed 5.2 kg, as logged.\n\nC3 is incorrect: the batch weighed 5 kg.",  # a number next to a verdict
     "C3 is incorrect: the batch weighed 5 kg.", "C3 is incorrect: the batch weighed 5.2 kg.", "The batch weighed 5.2 kg"),
])
async def test_review_with_verdicts_kept_still_fixes_numbers(cfg, fake, knowledge, text, old, new, conflict):
    reply = f"OLD: {old}\nNEW: {new}\nCONFLICT: {conflict}\nWHY: w"
    assert (await review(cfg, fake, knowledge, reply, text))[0] == text.replace(old, new)


@pytest.mark.anyio
async def test_review_with_verdicts_kept_still_follows_the_quote_rules(cfg, fake, knowledge):
    reply = "OLD: A1: 4.17\nNEW: 4.2\nCONFLICT: 5000 / 1200 = 4.17\nWHY: w"  # same verdict words, drops the label
    text, steps = await review(cfg, fake, knowledge, reply)
    assert text == REPORT and "skipped 'A1: 4.17' (the answer line would lose its label)" in steps


@pytest.mark.parametrize("new, why", [("A4: неверно", ""), ("A4: 486,5", ""), ("A4: 486,4", "486,4 is not stated")])
def test_unconfirmed_reads_decimal_commas(new, why):
    text = "Среднее 486,5 мг, значит утверждение неверно.\nA4: верно"
    result = unconfirmed(text, {"old": "A4: верно", "new": new, "conflict": "Среднее 486,5 мг, значит утверждение неверно"})
    assert result.startswith(why) and bool(result) == bool(why)


UNITS = ("The yield is 23.4 / 27.5 × 100 = 85.1 %. C1: the 85 % yield is consistent. The reagent costs 98.6 € per kg. "
         "The batch took 12 h. C2: the 12 % loss is plausible. Mass lost: 5.00 − 3.80 = 1.20 g. C3: a loss of 2.20 g.")


@pytest.mark.parametrize("old, new, conflict, why", [
    ("the 85 % yield", "the 85.1 % yield", "23.4 / 27.5 × 100 = 85.1 %", ""),
    ("a loss of 2.20 g", "a loss of 1.20 g", "5.00 − 3.80 = 1.20 g", ""),
    ("the 85 % yield", "the 98.6 % yield", "The reagent costs 98.6 € per kg.", "98.6 is not stated"),  # € ≠ %
    ("a loss of 2.20 g", "a loss of 98.6 g", "The reagent costs 98.6 € per kg.", "98.6 is not stated"),
    ("the 12 % loss", "the 12 h loss", "The batch took 12 h.", "12 measures something else"),  # % → h
])
def test_review_numbers_must_be_the_same_quantity(old, new, conflict, why):
    result = unconfirmed(UNITS, {"old": old, "new": new, "conflict": conflict})
    assert result.startswith(why) and bool(result) == bool(why)


def test_annotated_no_claim_loses_its_citation(client, fake):
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a liquid [S1]. Let me know if you need more [S1].")],
                    [content("C1: supports S1\nC2: no_claim")]]
    text = answer(chat(client))
    assert text.startswith("Ethanol is a liquid [S1]. Let me know if you need more.")


# --- conservative claim checks (c01) ---------------------------------------------------------------

LOOP_DRAFT = ("P = 1000 × 9.81 × 0.04 × 6 = 2354 W [S1]. So 2354 W is more than the 2.2 kW of the motor [S1]. "
              "Ethanol is blue [S1].\nA1: 2354 W\nClaim B: Incorrect, the motor is too small\n")


def test_computations_and_answer_lines_are_not_judged(cfg, fake, knowledge):
    fake.scripts = [SEARCH_ETHANOL, [content(LOOP_DRAFT)], [content("C3: contradicts S1 | Ethanol is colorless.")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c, [{"role": "user", "content": PUMP_TASK}])
    user = fake.bodies[2]["messages"][1]["content"]
    assert user.endswith("Claims:\nC3: Ethanol is blue.")  # one claim judged: no computation, no answer line
    assert answer(r) == ("P = 1000 × 9.81 × 0.04 × 6 = 2354 W. So 2354 W is more than the 2.2 kW of the motor. "
                         "Ethanol is colorless.\nA1: 2354 W\nClaim B: Incorrect, the motor is too small")
    assert "C1 unverified (computation: checked in code, not against sources)" in reasoning_text(r)


def test_derived_claims_judged_when_switched_off(cfg, fake, knowledge):
    cfg.verifier.skip_derived_claims = False
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [SEARCH_ETHANOL, [content(LOOP_DRAFT)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        chat(c, [{"role": "user", "content": PUMP_TASK}])
    user = fake.bodies[2]["messages"][1]["content"]
    assert "C1: P = 1000 × 9.81" in user and "A1: 2354 W" in user


def test_labelled_lines_judged_when_their_switch_is_off(cfg, fake, knowledge):
    cfg.verifier.skip_labelled_claims = False  # computations still skipped, labelled lines judged like prose
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [SEARCH_ETHANOL, [content(LOOP_DRAFT)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        chat(c, [{"role": "user", "content": PUMP_TASK}])
    user = fake.bodies[2]["messages"][1]["content"]
    assert "Claim B: Incorrect, the motor is too small" in user and "P = 1000 × 9.81" not in user


NOTES_DRAFT = ("The gas constant is R = 0.08206 L·atm/(mol·K). The radius is 5.29 × 10⁻¹¹ m. "
               "P = 1000 × 9.81 × 0.04 × 6 = 2354 W. So 2354 W is more than the 2.2 kW of the motor. "
               "In symbols, n = (3.5 atm × 12 L) / (R × 298 K) = 1.72 mol. The total is 2.5 × 4 = 1000 g. "
               "Given: Q = 0.04 m³/s and h = 6 m.")


@pytest.mark.anyio
async def test_a_stated_value_is_checked_and_the_note_says_what_was_done(cfg, fake, knowledge):
    cfg.verifier.computation_needs_arithmetic = True
    fake.chunks = [content("C1: not_said\nC2: not_said")]
    fake.scripts = [SEARCH_ETHANOL, [content(NOTES_DRAFT)]]
    report, reasoning, _ = await _run(cfg, fake, knowledge, PUMP_TASK)
    notes = {c["n"]: c["note"] for c in report["claims"]}
    assert not notes[1].startswith("computation") and not notes[2].startswith("computation")  # like any claim
    assert [notes[n] for n in (3, 4, 5, 6, 7)] == [
        "computation: recomputed in code",
        "computation: restates the task's or the answer's numbers",
        "computation: not recomputed (the check could not read it)",
        "computation: recomputed in code with another result, left as written",
        "computation: the task's own numbers repeated",
    ]
    assert {c["outcome"] for c in report["claims"]} == {"unverified"}
    assert [c["n"] for c in report["computations"]] == [3, 4, 5, 6, 7]  # the stated values are not among them
    assert "- C5 unverified (computation: not recomputed (the check could not read it)); from no task, source or" \
           " result: 3.5 atm, 12 L, 298 K\n" in reasoning


@pytest.mark.anyio
async def test_the_note_of_a_computation_under_the_old_rule(cfg, fake, knowledge):
    fake.scripts = [SEARCH_ETHANOL, [content(NOTES_DRAFT)]]
    report, reasoning, _ = await _run(cfg, fake, knowledge, PUMP_TASK)
    assert {c["note"] for c in report["claims"]} == {"computation: checked in code, not against sources"}
    assert report["judge_calls"] == [] and "from no task" not in reasoning  # nothing judged, the lines as before
    assert [c["n"] for c in report["computations"]] == [1, 2, 3, 4, 5, 6, 7]  # the record of their numbers is kept
    assert report["computations"][0]["numbers"] == [{"number": "0.08206", "unit": "L·atm", "origin": "assumed"}]


@pytest.mark.anyio
async def test_where_the_numbers_of_a_computation_come_from_in_the_report(cfg, fake, knowledge):
    cfg.verifier.computation_needs_arithmetic = True
    fake.scripts = [
        [tool_call("lookup_compound", '{"query": "caffeine"}', call_id="c1"), finish("tool_calls")],
        [content("That is 50 / 194.19 = 0.2575 mol. As a gas it would fill 0.2575 mol × 24.464 L/mol = 6.30 L.")],
    ]
    report, reasoning, _ = await _run(cfg, fake, knowledge, "I have 50 g of caffeine. How many moles is that?")
    assert [c["note"] for c in report["claims"]] == ["computation: recomputed in code"] * 2
    assert report["computations"] == [
        {"n": 1, "numbers": [{"number": "50", "origin": "given"}, {"number": "194.19", "origin": "source", "id": "S1"},
                              {"number": "0.2575", "unit": "mol", "origin": "result"}]},
        {"n": 2, "numbers": [{"number": "0.2575", "unit": "mol", "origin": "result"},
                              {"number": "24.464", "unit": "L/mol", "origin": "assumed"},
                              {"number": "6.30", "unit": "L", "origin": "result"}]}]
    assert "- C1 unverified (computation: recomputed in code)\n" in reasoning
    assert "- C2 unverified (computation: recomputed in code); from no task, source or result: 24.464 L/mol\n" in reasoning


LED_TASK = "The supply is 9 V and the LED needs 20 mA. Which resistor do I need?"


@pytest.mark.anyio
async def test_a_calculator_result_is_a_result_of_the_answer(cfg, fake, knowledge):
    cfg.verifier.computation_needs_arithmetic = True
    fake.chunks = [content("C2: not_said")]
    fake.scripts = [
        [tool_call("calculate", '{"expressions": ["(9 - 2) / 0.02"]}', call_id="k1"), finish("tool_calls")],
        [content("That is 350 Ω for the resistor. It dissipates 0.14 W.")],
    ]
    report, _, _ = await _run(cfg, fake, knowledge, LED_TASK)
    assert [c["note"].startswith("computation: restates") for c in report["claims"]] == [True, False]
    assert report["computations"] == [{"n": 1, "numbers": [{"number": "350", "unit": "Ω", "origin": "result"}]}]


@pytest.mark.parametrize("keep, expected", [(True, "Ethanol is a liquid. It is blue."), (False, "Ethanol is a liquid.")])
def test_contradiction_without_a_correction(cfg, fake, knowledge, keep, expected):
    cfg.verifier.keep_uncorrected = keep
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a liquid [S1]. It is blue [S1].")],
                    [content("C1: supports S1\nC2: contradicts S1")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == expected
    assert ("no correction: kept" in reasoning_text(r)) is keep


def test_echoes(cfg):
    prompt = cfg.verifier.judge_prompt  # its format example: "C2: contradicts S1 | the claim rewritten so that ..."
    assert echoes("the claim rewritten so that it agrees with S1", prompt)
    assert echoes("The claim, rewritten so that it agrees with S3.", prompt)
    assert echoes("Formula: the claim rewritten so that it agrees with S2", prompt)
    assert echoes("not_said", prompt)
    assert not echoes("Ethanol is colorless.", prompt)
    assert not echoes("Ethanol boils at 78.23 °C, so the claim is wrong.", prompt)
    assert not echoes("", prompt)


ECHO = "C1: supports S1\nC2: contradicts S1 | the claim rewritten so that it agrees with S1"


@pytest.mark.parametrize("ignore, keep, expected", [
    (True, True, "Ethanol is a liquid. It is blue."),
    (True, False, "Ethanol is a liquid."),
    (False, True, "Ethanol is a liquid. the claim rewritten so that it agrees with S1"),
])
def test_judge_echo_not_applied(cfg, fake, knowledge, ignore, keep, expected):
    cfg.verifier.ignore_prompt_echo, cfg.verifier.keep_uncorrected = ignore, keep
    cfg.verifier.judge_minimal_edits = False  # this switch alone (minimal edits would also refuse the echo)
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a liquid [S1]. It is blue [S1].")], [content(ECHO)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == expected
    assert ("correction repeats the judge instructions: ignored" in reasoning_text(r)) is ignore


BOILS = "Ethanol\nIts boiling point is 78.37 °C."


@pytest.mark.parametrize("claim, passage, correction, fixed", [
    ("Ethanol boils at 79 °C [S1].", BOILS, "Ethanol boils at 78.37 °C", "Ethanol boils at 78.37 °C [S1]."),
    ("Ethanol boils at 79 °C [S1].", BOILS, "Ethanol boils at 78.4 °C.", "Ethanol boils at 78.4 °C [S1]."),  # rounded
    ("Ethanol boils at **79 °C** [S1].", BOILS, "Ethanol boils at 78.37 °C", "Ethanol boils at **78.37 °C** [S1]."),
    ("It is blue [S1].", "Ethanol\nIt is a colorless liquid.", "Ethanol is colorless.", "Ethanol is colorless [S1]."),
    ("Этанол кипит при 79 °C [S1].", "Этанол\nТемпература кипения 78,37 °C.", "Этанол кипит при 78,37 °C.",
     "Этанол кипит при 78,37 °C [S1]."),
])
def test_minimal_edit_applied(claim, passage, correction, fixed):
    assert minimal_edit(claim, correction, passage) == (fixed, "")  # only the edited terms change


@pytest.mark.parametrize("claim, correction, why", [
    ("Ethanol boils at 79 °C [S1].", "Ethanol has a boiling point of 78.37 °C.",
     "not a minimal edit: rewrites 'boils at 79' as 'has a boiling point of 78.37'"),
    ("Ethanol boils at 79 °C [S1].", "Ethanol boils at 78.37 °C, not 79 °C as the answer says.",
     "not a minimal edit: adds"),
    ("Ethanol boils at 79 °C [S1].", "Ethanol boils at 80.1 °C.", "not stated in the source: 80.1"),
    ("Ethanol boils at 79 °C [S1].", "Ethanol boils at 78.0 °C.", "not stated in the source: 78.0"),  # finer than 78.37
    ("Ethanol boils at 79 °C [S1].", "**Ethanol boils at 79 °C.**", "not a minimal edit: it changes no value or term"),
    ("The equation is balanced [S1].", "The equation is not balanced.", "not a minimal edit: adds 'not'"),
    ("The equation is not balanced [S1].", "The equation is balanced.", "not a minimal edit: drops 'not'"),
    ("The equation is balanced [S1].", "The equation is unbalanced.",
     "not a minimal edit: changes 'balanced' to 'unbalanced'"),
    ("Statement B is true [S1].", "Statement B is false.", "not stated in the source: false"),
])
def test_minimal_edit_refused(claim, correction, why):
    fixed, said = minimal_edit(claim, correction, f"{BOILS} An unbalanced equation is not balanced.")
    assert fixed is None and said.startswith(why)


@pytest.mark.parametrize("claim, passage, correction", [  # the passage states what the edit takes out too
    ("Galena has the rock salt (halite) structure.",
     "Galena, PbS, has the same cubic crystal structure as halite (rock salt), like sodium chloride.",
     "Galena has the rock salt (galena) structure."),
    ("The proton mass has a standard uncertainty of 5.2 × 10⁻³⁷ kg.",
     "proton mass = 1.67262192595e-27 kg (standard uncertainty 5.2e-37 kg); the electron mass uncertainty is 5.1e-40 kg.",
     "The proton mass has a standard uncertainty of 5.1 × 10⁻⁴⁰ kg."),
    ("Iron melts at 1538 °C and boils at 2862 °C.", "Iron: melting point 1538 °C, boiling point 2862 °C.",
     "Iron melts at 2862 °C and boils at 2862 °C."),
    ("Nitrogen makes up 78 % of air; oxygen 21 %.", "Dry air contains 78 % nitrogen and 21 % oxygen by volume.",
     "Nitrogen makes up 21 % of air; oxygen 21 %."),
])
def test_correction_of_a_term_the_source_states_refused(claim, passage, correction):
    fixed, said = minimal_edit(claim, correction, passage)
    assert fixed is None and said.startswith("not a contradiction: the source also states")


REWRITE = "C1: supports S1\nC2: contradicts S1 | It is not blue, ethanol is a colorless liquid."


@pytest.mark.parametrize("on, expected", [
    (True, "Ethanol is a liquid. It is blue."),
    (False, "Ethanol is a liquid. It is not blue, ethanol is a colorless liquid."),
])
def test_judge_correction_not_a_minimal_edit(cfg, fake, knowledge, on, expected):
    cfg.verifier.judge_minimal_edits = on
    fake.scripts = [SEARCH_ETHANOL, [content("Ethanol is a liquid [S1]. It is blue [S1].")], [content(REWRITE)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == expected
    steps = reasoning_text(r)
    assert ("C2 judge: contradicts S1, correction not applied (not a minimal edit: adds 'not'): It is not blue, "
            "ethanol is a colorless liquid." in steps) is on
    assert ("C2 corrected from S1" in steps) is not on


# --- arithmetic ---------------------------------------------------------------------------------------


def test_wrong_product_fixed_in_place():
    draft = "The mass of CaO is 0.0500 × 56.08 = 3.80 g, so 5.00 − 2.80 = 2.20 g of CO2 leaves."
    fixed, fixes, checked = fix_arithmetic(draft, 0.005)
    assert fixed == "The mass of CaO is 0.0500 × 56.08 = 2.80 g, so 5.00 − 2.80 = 2.20 g of CO2 leaves."
    assert fixes == [{"expression": "0.0500 * 56.08", "stated": "3.80", "fixed": "2.80"}] and checked == 2


@pytest.mark.parametrize("draft, expected", [
    ("Margin:\n- (800 - 2) / 800 × 100 = 99.75%", None),
    ("Margin:\n  - (800 - 2) / 800 × 100 = 90.00%", "Margin:\n  - (800 - 2) / 800 × 100 = 99.75%"),
    ("> * (6 - 1) × 2 = 10 kg", None),
    ("-5 × 2 = -10", None),
    ("-5 × 2 = 10", "-5 × 2 = -10"),
])
def test_list_marker_results_not_negated(draft, expected):
    fixed, fixes, checked = fix_arithmetic(draft, 0.005)
    assert checked == 1 and fixed == (expected or draft) and len(fixes) == (expected is not None)


@pytest.mark.parametrize("draft", [
    "n = 2.00 g / 138.12 g/mol = 0.01448 mol",
    r"$$\frac{2.10}{2.609} \times 100\% = 80.5\%$$",
    "1 atm = 101.325 kPa",
    "E = mc^2 = 9.0 × 10^16 J",
    "The yield is 2.10 / 2.609 × 100 % ≈ 80 %.",
])
def test_right_or_not_arithmetic_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


# Regression (user's vanillin test on #28): correct percent results were rewritten as "0.8%" and "0.0%".
@pytest.mark.parametrize("draft", [
    "The yield is 0.0986/0.1236 = 79.8% ≈ 80%.",
    r"$$\frac{80.0\%}{87.4\%} = 91.5\%$$",
    "x = 0.0986/0.1236 × 100% = 79.8%",
    r"\frac{0.0986}{0.1236} \times 100\% = 79.8\%",
    "x = 0.0986/0.1236 × 100% = 79.8",
    "2.10/2.609 × 100 = 80.5%",
    "0.0986/0.1236 = 0.798",
    "80% / 90% = 88.9%",
    "0.25 × 0.80 = 20%",
    "15% × 200 = 30",
    "purity = 96% × 0.90 = 86.4%",
])
def test_percent_results_read_every_way(draft):
    fixed, fixes, checked = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == [] and checked == 1


@pytest.mark.parametrize("draft, expected", [
    ("0.0986/0.1236 = 50%", "0.0986/0.1236 = 80%"),
    ("0.0986/0.1236 = 50.0%", "0.0986/0.1236 = 79.8%"),
    ("0.0986/0.1236 × 100% = 50.0%", "0.0986/0.1236 × 100% = 79.8%"),
    ("2.10/2.609 × 100 = 50.0%", "2.10/2.609 × 100 = 80.5%"),
    ("80% / 90% = 50.0%", "80% / 90% = 88.9%"),
    ("0.0986/0.1236 = 0.5", "0.0986/0.1236 = 0.8"),
])
def test_percent_results_wrong_every_way_are_fixed(draft, expected):
    assert fix_arithmetic(draft, 0.005)[0] == expected


@pytest.mark.parametrize("draft", [
    "15% × 200 = 40",  # 30 or 3000: the intended reading is not clear
    "3 / 1 = 50%",  # 300 % or 3 %: not clear
])
def test_ambiguous_wrong_results_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


def test_scientific_and_russian_results():
    fixed, fixes, _ = fix_arithmetic("N = 0.0555 × 6.022 × 10^23 = 3.00 × 10^22 молекул", 0.005)
    assert fixes[0]["fixed"] == "3.342 × 10^22" and "= 3.342 × 10^22 молекул" in fixed
    fixed, fixes, _ = fix_arithmetic("m = 0,0500 моль × 56,08 г/моль = 3,80 г", 0.005)
    assert fixes[0]["stated"] == "3,80" and fixed.endswith("= 2.80 г")


# c01: a result in another SI prefix of its chain is not wrong; grouped numbers are one number.
@pytest.mark.parametrize("draft", [
    "P = 1000 × 9.81 × 0.04 × 6 W = 2.35 kW",
    "P = 1000 × 9.81 × 0.04 × 6 = 2.35 kW",
    "P = 2.5 × 980 = 2.45 = 2.45 kW",  # the prefix after the next "="
    "E = 15 000 mA·h × 3.7 V = 55.5 W·h",
    "m = 250 mg × 6 = 1.5 g",
    "t = 0.004 s × 500 = 2000 ms",
    "E = 18 500 мА·ч × 3,7 В = 68,45 Вт·ч",
])
def test_prefix_readings_left_alone(draft):
    fixed, fixes, checked = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == [] and checked == 1


@pytest.mark.parametrize("draft, expected", [
    ("P = 1000 × 9.81 × 0.04 × 6 W = 3.35 kW", "P = 1000 × 9.81 × 0.04 × 6 W = 2.35 kW"),
    ("m = 250 mg × 6 = 2.5 g", "m = 250 mg × 6 = 1.5 g"),
    ("E = 15 000 mA·h × 3.7 V = 60.0 W·h", "E = 15 000 mA·h × 3.7 V = 55.5 W·h"),
    ("t = 0.004 s × 500 = 3000 ms", "t = 0.004 s × 500 = 2000 ms"),
    ("Q = 12 500 × 4 = 40 000", "Q = 12 500 × 4 = 50000"),
])
def test_wrong_under_every_reading_still_fixed(draft, expected):
    assert fix_arithmetic(draft, 0.005)[0] == expected


def test_prefix_readings_switched_off():
    assert fix_arithmetic("m = 250 mg × 6 = 1.5 g", 0.005, prefixes=False)[0] == "m = 250 mg × 6 = 1500.0 g"


@pytest.mark.parametrize("draft", [
    "Q = 12 500 × 4 = 50 000",
    "Q = 12 500 × 4 = 50 000",
    r"$Q = 12\,500 \times 4 = 50\,000$",
    "x = 1,234.5 × 2 = 2,469",
    "x = 1 234,5 × 2 = 2 469 г",
    "h = 6.626 070 15 × 2 = 13.25",  # cannot be read as one expression: skipped
    "E = 24 000 мА·ч × 3,6 В = 86,4 Вт·ч",
])
def test_grouped_numbers_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


@pytest.mark.parametrize("draft", [  # recorded drafts (c02-s5-09, c01-s3-11): all were "fixed" to 49:50, 19:15, ...
    "- Convert to UTC: 10:50 - 1 hour = 09:50 UTC",
    "- Convert to H local time (UTC-4): 17:15 + 4 hours = 21:15 H local time",
    "- Convert to F local time: 18:50 - 2 = 16:50 F local time",
    "Lisbon 07:40 UTC+0 = 07:40 UTC. Helsinki 14:15 UTC+2 = 12:15 UTC.",
    "Departure at 22 + 3 = 01:00 the next day",  # a clock time as the result
])
def test_clock_times_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


@pytest.mark.parametrize("draft", [  # recorded drafts that main "fixed" (to 0.120, 88, 0.7, 28, 101, 54, 40.0, ...)
    "- H₂SO₄: 60.0 mL × 2.00 mol/L = 0.0600 L × 2.00 mol/L = 0.120 mol.",  # a step of a chain, after its unit
    "Allowable force = (250/3.0) MPa × 113.1 mm² = 83.33 MPa × 113.1 mm² = 9,425 N",
    "Remaining = 100% × (1 - 0.005)^25 = 100% × 0.995^25 = 100% × 0.881 ≈ 88.1%",  # ... after its %
    "- Относительное снижение риска = (4% − 3%) / 4% = 1%/4% = 25%",
    r"$$I = 2.0\,\text{A} \times \frac{6.0}{6.0 + 3.0} = 2.0 \times \frac{6.0}{9.0} = 1.333\,\text{A}$$",  # LaTeX
    r"$E = 408 \cdot (1 - 0.14) = 408 \cdot 0.86 = 350.88 \text{ kWh}$",
    r"\ln(10^{12}) = 12 \ln(10) = 12 \cdot 2.302585 = 27.631",  # a function after the result
    "= 3.785411784 × 100 ÷ 56.32704 = 6.720416667 L/100 km",  # × 100 is no power of ten
    r"$P_2 = P_1 \times (1 - 0.20) = 1.25 \times 0.80 = 1.00$",  # a times sign before "(", not italics
    "C_исходная = C_аликвоты × (100.0 мл / 10.00 мл) = 0.0820 × 10 = 0.820 моль/л",
    "**Sugars per bar:** 22.0 g per 100 g × 0.40 = 8.8 g",  # "per" belongs to the math
    "| Правильная доля = 1 — 0.95^12 = 46% |",  # a dash written as a minus
    r"$Q = 1{,}20 \times 4{,}19 \times 75 = 377{,}1$ кДж.",  # LaTeX decimal comma
    "A1: да (3 марта + 14 недель = 3 марта + 98 дней = 9 июня)",  # a date
    "giving 2(1)(1) + 1 = 3 peaks",  # an implied product
    # probes of right statements the check had "fixed" (to 0.5 km, 32.0 h, 51.0 m, -14 min, 1, -2, -10, -4):
    "2 km + 500 m = 2.5 km", "2 h + 30 min = 2.5 h", "1 m + 50 cm = 1.5 m", "1 h - 15 min = 45 min",  # mixed units
    "1 TB / 1 GB = 1000", "1 GB / 1 MB = 1024",  # one unit, different prefixes
    "pages 10-12 = 3 pages", "years 2010-2020 = 11 years", "items 3–7 = 5 items",  # ranges
])
def test_misread_expressions_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


@pytest.mark.parametrize("draft, expected", [
    ("Total: 2 h + 3 h = 6 h", "Total: 2 h + 3 h = 5 h"),
    ("A2: (1000 − 800) / 800 = 0.30", "A2: (1000 − 800) / 800 = 0.25"),  # a label's colon is no clock time
    ("**S7:** (4.2-3.8)/3.8 × 100 = 12.5%", "**S7:** (4.2-3.8)/3.8 × 100 = 10.5%"),
    ("E = 1932 Вт × 4,333 мин / 60 = 0,1388 кВт·ч = 500 кДж",  # a unit with "·" is no operator
     "E = 1932 Вт × 4,333 мин / 60 = 0.1395 кВт·ч = 500 кДж"),
    ("- Total: 162 + 240 + 36 + 12 = 350 kcal per 100 g", "- Total: 162 + 240 + 36 + 12 = 450 kcal per 100 g"),
    ("n = (5.00 × 10⁻³) / (4.005 × 10⁻²⁵) = 1.248 × 10²³ m⁻³", "n = (5.00 × 10⁻³) / (4.005 × 10⁻²⁵) = 1.248 × 10^22 m⁻³"),
    ("12-10 = 3", "12-10 = 2"),  # a tight subtraction with the larger number first is no range
    ("100 W × 2 h = 300 Wh", "100 W × 2 h = 200 Wh"),  # units that multiply are no mix
])
def test_hours_and_labelled_lines_still_checked(draft, expected):
    assert fix_arithmetic(draft, 0.005)[0] == expected


@pytest.mark.parametrize("draft", [  # recorded drafts (base-suite-s7 math-dev-006 and -024): "fixed" to 3 and 2
    "2. Substitute into the first equation: 3x + 2(5x - 5) = 16\n3. Simplify: 3x + 10x - 10 = 16 → 13x = 26 → **x = 2**",
    "**Шаг 3:** Вынесем $2^x$ за скобки:\n$2^x \\left(2 + \\frac{1}{2}\\right) = 40$\n$2^x \\cdot \\frac{5}{2} = 40$",
    # equations: a letter right after a number is an unknown, not a unit
    "3x + 10x - 10 = 16", "13x - 10 = 16", "2x + 5 = 12", "y = 3x + 2 = 8", "3x + 10x = 26", "2 × 3x = 12",
    "5x - 3 = 2x + 9", "2x + 4 = 8x", "2x^2 + 3x - 5 = 0", "(2 + 3)x = 15", "2^x (2 + 1/2) = 40", "x (2 + 3) = 10",
    "2x = 10", "x + 5 = 12", "3a + 2b = 7", "y = 3x + 2", "n = 4",
    "2x(3 + 1) = 16", "2x (3 + 1) = 16", "3y(2 - 1) = 3",  # a letter glued to the digit before a bracket
    "3x + 10x = 26\n13x = 26",  # the result ends at its line: "26", not "26\n13" with a unit "x" after it
    "5t + 3t = 16 m, so t = 2 s", "3x + 10x = 26 i.e. x = 2",  # the result's unit is not the terms' letter
    "3х + 2 = 11", "3х + 10х − 10 = 16",  # the Cyrillic х of Russian algebra
    r"$C = 2\pi r = 2\pi \times 3 = 18.85$", r"\(C = 2\pi r = 2\pi \times 3 = 18.85\)",  # main: "fixed" to 6.00
])
def test_algebra_left_alone(draft):
    for latex in (False, True):
        fixed, fixes, checked = fix_arithmetic(draft, 0.005, latex=latex)
        assert fixed == draft and fixes == [] and checked == 0


@pytest.mark.parametrize("draft, expected", [
    ("5 m + 3 m = 9 m", "5 m + 3 m = 8 m"),
    ("2.5 kg × 4 = 12 kg", "2.5 kg × 4 = 10 kg"),
    ("120 km / 2 h = 50 km/h", "120 km / 2 h = 60 km/h"),
    ("3 × 150 = 350", "3 × 150 = 450"),
    ("T = 25 °C + 273.15 = 289.15 K", "T = 25 °C + 273.15 = 298.15 K"),  # a bare number beside a spaced unit
    ("12V - 5V = 6 V", "12V - 5V = 7 V"),  # a one-letter unit without its space, in every term and after the result
    ("2 x (3 + 1) = 9", "2 x (3 + 1) = 8"),  # x with a space before it: a times sign, as before
    ("2 × (3 + 1) = 9", "2 × (3 + 1) = 8"),
    ("4h / 8h × 100 = 60%", "4h / 8h × 100 = 50%"),  # % is a unit of the result
])
def test_units_still_fixed_beside_the_algebra_guard(draft, expected):
    for latex in (False, True):
        assert fix_arithmetic(draft, 0.005, latex=latex)[0] == expected


def test_a_result_ends_at_its_line():  # was taken for a step of a chain ("16\n2 × 3"), so never checked
    assert fix_arithmetic("2 + 14 = 15\n2 × 3 = 6", 0.005)[0] == "2 + 14 = 16\n2 × 3 = 6"
    fixed, fixes, checked = fix_arithmetic("n = 1 000 × 2 = 2 000 × 3 = 6 000", 0.005)  # grouped on one line: as before
    assert fixed == "n = 1 000 × 2 = 2 000 × 3 = 6 000" and fixes == [] and checked == 1


@pytest.mark.parametrize("draft, expected", [
    ("m = 0.0500 × 56.08 = 3.80 g.\n\nA1: 3.80 g", "m = 0.0500 × 56.08 = 2.80 g.\n\nA1: 2.80 g"),
    ("m = 0.0500 × 56.08 = 3.80 g.\n- **A1:** 3.80 g of CaO", "m = 0.0500 × 56.08 = 2.80 g.\n- **A1:** 2.80 g of CaO"),
    ("m = 0,0500 × 56,08 = 3,80 г\nА1: 3,80 г", "m = 0,0500 × 56,08 = 2.80 г\nА1: 2.80 г"),
])
def test_answer_line_with_the_old_wrong_result_fixed(draft, expected):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    out, lines = fix_answer_lines(fixed, fixes)
    assert out == expected and lines[0]["on"] == "answer line" and lines[0]["fixed"] == "2.80"


@pytest.mark.parametrize("draft", [
    "m = 0.0500 × 56.08 = 3.80 g.\nA1: 3.8 g",  # not exactly the old value
    "m = 0.0500 × 56.08 = 3.80 g.\nSo the mass is 3.80 g.",  # not a labelled answer line
    "m = 0.0500 × 56.08 = 3.80 g.\nA1: 13.80 g",  # part of another number
    "m = 0.0500 × 56.08 = 3.80 g.\nA1: 3.80 g, not 3.80 kg",  # stated twice on the line
    "a = 2 × 3 = 7, b = 2 × 4 = 7.\nA1: 7",  # the old value fixed two ways
])
def test_answer_lines_otherwise_kept(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixes and fix_answer_lines(fixed, fixes) == (fixed, [])


@pytest.mark.parametrize("on", [True, False])
def test_answer_line_follows_the_arithmetic_fix(cfg, fake, knowledge, on):
    cfg.verifier.arithmetic_answer_lines = on
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("The mass of CaO is 0.0500 × 56.08 = 3.80 g.\n\nA1: 3.80 g")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r).endswith("A1: 2.80 g" if on else "A1: 3.80 g")
    assert ("answer line: 3.80 → 2.80" in reasoning_text(r)) is on


# c10d: a fix carried forward to the later uses of the stale value (c7 cluster P), in free-form answers.
def carried(draft, request="", task=""):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005, task=task)
    applied = [f for f in fixes if "note" not in f]
    out, trace = carry_forward(fixed, applied, request, task)
    return out, trace, applied


@pytest.mark.parametrize("draft, expected", [
    ("The label says 350 kcal. 3 × 150 = 350 kcal, so 350 kcal in all.",  # not before the fix
     "The label says 350 kcal. 3 × 150 = 450 kcal, so 450 kcal in all."),
    ("E = 3 × 150 = 350 kcal. Then 350 kcal and 350 g, not 1350 kcal or 350.5 kcal.",  # units must match
     "E = 3 × 150 = 450 kcal. Then 450 kcal and 350 g, not 1350 kcal or 350.5 kcal."),
    ("share = 7 / 20 × 100 = 30 %. So 30 % of 30 bars.", "share = 7 / 20 × 100 = 35 %. So 35 % of 30 bars."),
    ("n = 3 × 10 = 35. Then 35 % and 35 + 5 = 40.", "n = 3 × 10 = 30. Then 35 % and 30 + 5 = 40."),  # % vs plain
    ("m = 0,5 × 7 = 3,6 г. Итого 3,6 г, а не 13,6 г или 3,65 г.",  # Russian decimal comma
     "m = 0,5 × 7 = 3.5 г. Итого 3.5 г, а не 13,6 г или 3,65 г."),
    ("E = 3 × 150 = 350 kcal. Left: 350 − 200 = 150 kcal.",  # a bare input of a later computation
     "E = 3 × 150 = 450 kcal. Left: 450 − 200 = 150 kcal."),
])
def test_fix_carried_to_later_uses(draft, expected):
    out, trace, fixes = carried(draft)
    assert out == expected and fixes[0]["carried"] == len(trace) >= 1
    old, new, expression = fixes[0]["stated"], fixes[0]["fixed"], fixes[0]["expression"]
    assert trace[0] == f"> carried: {old} → {new} (after the fix of {expression} = {old})"


@pytest.mark.parametrize("draft, asked, task, why", [
    ("3 × 150 = 350 kcal. The label's 350 kcal is right.", "The label says 350 kcal per bar.", "",
     "> not carried: 350 is in the request, maybe given data"),
    ("3 × 150 = 350 kcal. The label says: one bar gives 350 kcal of energy per serving.", "",
     "The label says: one bar gives 350 kcal of energy per serving. Check it.", ""),  # quoted from the task
    ("3 × 150 = 350 kcal; 700 / 2 = 350 kcal.", "", "", "> not carried: 350 is also the value of 700 / 2"),
    ("3 × 150 = 350 kcal. Group sizes: 350, 120.", "", "", ""),  # a bare number in prose: maybe another quantity
    ("a = 2 × 3 = 7, b = 2 × 4 = 7. So 7 in all.", "", "", "> not carried: 7 was fixed to 2 different values"),
    ("Cost: 4 × 4 = 17. Meet at 17:00, or at 9:17.", "", "", ""),  # a clock time's hour or minutes: not the value
    ("Boxes: 2 × 3 = 7. A week has 7 days, so we ship on day 7.", "", "", ""),  # a bare result: other quantities
    ("Score: 12 / 4 = 4. Table 4 lists 4 teams; step 4 is the last.", "", "", ""),  # and labels keep their numbers
    ("x = 2 × 6 = 13\n\n## 13. Next section", "", "", ""),
    ("- Path 2: S1 → S3 → S4 → S6 → S8 = 3 + 2 + 6 + 3 + 1 = 14 days\n"  # recorded c02-s5-04: 14 is also path 3's
     "- Path 3: S1 → S3 → S5 → S6 → S8 = 3 + 2 + 5 + 3 + 1 = 14 days\n"  # right total, so a later 14 may mean that
     "S5 is on path 3 with duration 14 days.", "", "",
     "> not carried: 14 is also the value of 3 + 2 + 5 + 3 + 1"),
])
def test_fix_not_carried(draft, asked, task, why):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005, task=task)
    out, trace, applied = carried(draft, asked, task)
    assert out == fixed and all(f["carried"] == 0 for f in applied)
    assert all(t.startswith(why) for t in trace) and bool(trace) is bool(why)


def test_no_carry_into_a_result_the_check_does_not_read():  # the algebra guard leaves "3x + … = 15" unread
    out, trace, applied = carried("First 2 × 8 = 15. Then 3x + 10x - 10 = 15, so 13x = 25. Total 15 + 4 = 19.")
    assert out == "First 2 × 8 = 16. Then 3x + 10x - 10 = 15, so 13x = 25. Total 16 + 4 = 19."
    assert applied[0]["carried"] == 1 and trace == ["> carried: 15 → 16 (after the fix of 2 * 8 = 15)"]


@pytest.mark.anyio
@pytest.mark.parametrize("on", [True, False])
async def test_carried_fix_recomputes_later_steps(cfg, fake, knowledge, on):
    cfg.verifier.carry_fixes_forward = on
    fake.chunks = [content("C1: not_said")]
    question = "A bar has three portions of 150 kcal each, and a walk burns 200 kcal. How much energy is left?"
    draft = ("Energy: 3 × 150 = 350 kcal.\nThe bar gives 350 kcal, so after the walk 350 − 200 = 150 kcal are left."
             " So 150 kcal remain.")
    items = [i async for i in Verifier(cfg, fake.client(cfg.model_backend), knowledge).verify(question, draft, Sources())]
    result, steps = items[-1], "".join(i.get("reasoning_content", "") for i in items[:-1])
    if on:  # one extra pass recomputes 450 − 200; its own fix is not carried again
        assert result.answer == ("Energy: 3 × 150 = 450 kcal.\nThe bar gives 450 kcal, so after the walk"
                                 " 450 − 200 = 250 kcal are left. So 150 kcal remain.")
        assert steps.count("> carried: 350 → 450 (after the fix of 3 * 150 = 350)") == 2
        assert [a.get("carried") for a in result.arithmetic] == [2, None] and result.arithmetic[1]["fixed"] == "250"
    else:  # as before
        assert result.answer == ("Energy: 3 × 150 = 450 kcal.\nThe bar gives 350 kcal, so after the walk"
                                 " 350 − 200 = 150 kcal are left. So 150 kcal remain.")
        assert "carried" not in steps and result.arithmetic == [
            {"expression": "3 * 150", "stated": "350", "fixed": "450"}]
# c4: false corrections from a misread left side.
@pytest.mark.parametrize("draft", [
    "growth = ($52.10 − $48.00) / $48.00 × 100 = 8.5 %",
    "margin = ($2,500,000 − $1,750,000) / $2,500,000 × 100 = 30.0 %",
    "growth = (v₂ − v₁) / 48.00 × 100 = 8.5 %",
    "rate = 2.6B / (30×24×60×60) = 1003",
    "KE = ½ · 800 kg · (20.0 m/s)² = 160,000 J",
    "μ0 = 2π × 10⁻³ = 6.283 × 10⁻³",
    "ratio = 8.4 × 10⁷ ÷ 2.1 × 10⁶ = 40",
    "t = 7.5 × 10⁹ / 250 × 10⁶ = 30",
    "250 × 10⁶ bytes/s = 250 MB/s",
    "10⁹ bits/s = 1 Gbit/s",
    r"$(5.00 \times 10^{-3}) = 5.00 \times 10^{-5}$",
    "10 Gbit/s × 60 s = 75 GB",  # unit conversions
    "4 MB × 3 = 12000000 bytes",
    "2 m × 3 = 600 cm",
    "$1,200 × 3 = $3,600",
])
def test_misread_left_sides_left_alone(draft):
    fixed, fixes, _ = fix_arithmetic(draft, 0.005)
    assert fixed == draft and fixes == []


@pytest.mark.parametrize("draft, expected", [
    ("growth = (49.21 − 46.00) / 46.00 × 100 = 9.0 %", "growth = (49.21 − 46.00) / 46.00 × 100 = 7.0 %"),
    ("ratio = 6.4 × 10⁷ ÷ 2.0 × 10⁶ = 30", "ratio = 6.4 × 10⁷ ÷ 2.0 × 10⁶ = 32"),
    ("$1,200 × 3 = $3,400", "$1,200 × 3 = $3600"),
    ("**2.5 × 4 = 12 kg**", "**2.5 × 4 = 10 kg**"),
    ("2 h × 60 = 100 min", "2 h × 60 = 120 min"),  # not a prefixed unit: plain arithmetic
    ("4.98 × 950 = 5,731", "4.98 × 950 = 4731"),  # a true slip
])
def test_whole_left_sides_still_fixed(draft, expected):
    fixed, fixes, checked = fix_arithmetic(draft, 0.005, max_change=100)
    assert fixed == expected and len(fixes) == checked == 1


def test_strict_parse_switched_off():
    fixed, (fix,), _ = fix_arithmetic("ratio = 6.4 × 10⁷ ÷ 2.0 × 10⁶ = 32", 0.005, strict=False)
    assert fix["fixed"] == "3.200 × 10^13" and fixed.endswith("= 3.200 × 10^13")


# verifier.arithmetic_latex: arithmetic inside \( \) or \[ \], and with units in \text{…}.
@pytest.mark.parametrize("draft, expected", [
    (r"It is \(2 \times 3 = 7\).", r"It is \(2 \times 3 = 6\)."),
    (r"\(\frac{12}{4} = 4\)", r"\(\frac{12}{4} = 3\)"),
    (r"\( 3 \cdot 4 = 13 \)", r"\( 3 \cdot 4 = 12 \)"),
    (r"\[ \left( 2 + 3 \right) \times 4 = 25 \]", r"\[ \left( 2 + 3 \right) \times 4 = 20 \]"),
    ("- \\(72 + 90 = 152\\)", "- \\(72 + 90 = 162\\)"),
    (r"\(70 \times 0{,}80 = 58\)", r"\(70 \times 0{,}80 = 56\)"),
    (r"$5\,\text{m} + 3\,\text{m} = 9\,\text{m}$", r"$5\,\text{m} + 3\,\text{m} = 8\,\text{m}$"),
    (r"\(C = 10\,\mu\text{F} \times 2 = 30\,\mu\text{F}\)", r"\(C = 10\,\mu\text{F} \times 2 = 20\,\mu\text{F}\)"),
    ("Путь: \\[\n72 \\text{ км/ч} \\times 0{,}5 \\text{ ч} = 26 \\text{ км}\n\\]",
     "Путь: \\[\n72 \\text{ км/ч} \\times 0{,}5 \\text{ ч} = 36 \\text{ км}\n\\]"),
])
def test_latex_read_with_the_switch(draft, expected):
    assert fix_arithmetic(draft, 0.005, latex=True)[0] == expected
    fixed, fixes, checked = fix_arithmetic(draft, 0.005)  # off: not read, as before
    assert fixed == draft and fixes == [] and checked == 0


@pytest.mark.parametrize("draft, expected", [  # read already without the switch
    (r"$\frac{12}{4} = 4$", r"$\frac{12}{4} = 3$"),
    (r"$2 \times 3 = 7$", r"$2 \times 3 = 6$"),
    (r"$\left( 2 + 3 \right) \times 4 = 25$", r"$\left( 2 + 3 \right) \times 4 = 20$"),
])
def test_latex_in_dollars_read_either_way(draft, expected):
    for latex in (False, True):
        assert fix_arithmetic(draft, 0.005, latex=latex)[0] == expected


@pytest.mark.parametrize("draft", [
    r"\(100 - 30 = 70\%\)",
    r"\(x = \frac{7 + 13}{4} = \frac{20}{4} = 5\)",
    r"\( t = 9/12 = 0.75 \)",
    r"\(R = \frac{9\,\text{V}}{0.02\,\text{A}} = 450\,\Omega\)",
    r"\(\frac{405 \text{ км}}{162 \text{ км/ч}} = 2,5 \text{ ч}\)",
    r"\(2x^2 - 7x - 15 = 0\)",
])
def test_right_latex_left_alone(draft):
    for latex in (False, True):
        fixed, fixes, _ = fix_arithmetic(draft, 0.005, latex=latex)
        assert fixed == draft and fixes == []


@pytest.mark.parametrize("on", [True, False])
def test_latex_arithmetic_switch(cfg, fake, knowledge, on):
    assert cfg.verifier.arithmetic_latex is False  # shipped off until its replay on recorded drafts
    cfg.verifier.arithmetic_latex = on
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(r"It is \(2 \times 3 = 7\).")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == (r"It is \(2 \times 3 = 6\)." if on else r"It is \(2 \times 3 = 7\).")


@pytest.mark.parametrize("draft, would_be", [
    ("2.5 × 4 = 1000", "10"),
    ("2.5 × 4 = 0.05", "10.00"),
    ("-5 × 2 = 10", "-10"),  # sign flip
    ("2 × 0.5 = 0", "1"),
])
def test_large_changes_only_reported(draft, would_be):
    fixed, (fix,), checked = fix_arithmetic(draft, 0.005, max_change=100)
    assert fixed == draft and checked == 1
    assert fix["fixed"] == would_be and fix["note"] == "not fixed: change too large to be a slip"
    assert fix_arithmetic(draft, 0.005, max_change=0)[0].endswith(f"= {would_be}")  # no limit: fixed as before


@pytest.mark.parametrize("draft, would_be", [
    ("2.5 hours / 5 = 30 minutes", "0"),  # 0.5 at the stated precision: a change to zero
    ("2.5 hours / 5 = 30", "0"),
    ("0.6 / 4 = 15", "0"),
])
def test_change_to_zero_only_reported(draft, would_be):
    fixed, (fix,), _ = fix_arithmetic(draft, 0.005, max_change=100)
    assert fixed == draft and fix["fixed"] == would_be and fix["note"] == "not fixed: change too large to be a slip"
    assert fix_arithmetic(draft, 0.005, max_change=0)[0] != draft  # no limit: fixed as before


@pytest.mark.parametrize("draft, would_be", [
    ("Payback: €1224 / €4200 = 3.43 years", "0.29"),  # meant 4200 / 1224
    ("t = 12 / 48 = 4.0 h", "0.2"),
])
def test_reciprocal_result_only_reported(draft, would_be):
    fixed, (fix,), _ = fix_arithmetic(draft, 0.005, max_change=100)
    assert fixed == draft and fix["fixed"] == would_be
    assert fix["note"] == "result is the reciprocal: division written the other way round?"
    assert fix_arithmetic(draft, 0.005, max_change=0)[0] != draft


def test_large_change_only_in_the_trace(cfg, fake, knowledge):
    assert cfg.verifier.arithmetic_max_change == 100
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("It is 2.5 × 4 = 1000.")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "It is 2.5 × 4 = 1000."
    assert "1 calculation recomputed, 0 fixed" in reasoning_text(r)
    assert "2.5 * 4 = 1000: not fixed: change too large to be a slip (would be 10)" in reasoning_text(r)


def test_plain_answer_shows_the_fixed_result(cfg, fake, knowledge):
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("The mass of CaO is 0.0500 × 56.08 = 3.80 g.")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "The mass of CaO is 0.0500 × 56.08 = 2.80 g."
    assert "Arithmetic: 1 calculation recomputed, 1 fixed" in reasoning_text(r)
    assert "0.0500 * 56.08 = 3.80 → 2.80" in reasoning_text(r)


def test_arithmetic_check_switched_off(cfg, fake, knowledge):
    cfg.verifier.arithmetic_check = False
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("It is 2 × 3 = 7.")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "It is 2 × 3 = 7." and "Arithmetic:" not in reasoning_text(r)


@pytest.mark.anyio
async def test_report_lists_arithmetic_fixes(cfg, fake, knowledge):
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("It is 2 × 3 = 7.")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": "q"}])]
    report = next(i["verification"] for i in items if "verification" in i)
    assert report["arithmetic"] == [{"expression": "2 * 3", "stated": "7", "fixed": "6"}]


# --- domain checkers ----------------------------------------------------------------------------------


def test_checker_fixes_the_answer_silently(cfg, fake, knowledge):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("Water forms as H2 + O2 → H2O in a flame.")]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c)
    assert answer(r) == "Water forms as 2H2 + O2 → 2H2O in a flame."
    assert "Check element_balance: 1 finding" in reasoning_text(r) and "(rebalanced)" in reasoning_text(r)


@pytest.mark.anyio
async def test_checker_findings_in_the_report_and_off_switch(cfg, fake, knowledge):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("It is NaCl → Na2O here.")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": "q"}])]
    (finding,) = next(i["verification"] for i in items if "verification" in i)["checks"]
    assert finding["checker"] == "element_balance" and finding["fixed"] is None
    cfg.verifier.checkers = []
    fake.scripts = [[content("Water forms as H2 + O2 → H2O.")]]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": "q"}])]
    assert next(i["content"] for i in items if "content" in i) == "Water forms as H2 + O2 → H2O."


@pytest.mark.parametrize("clear_only, out", [(True, "Then S1 → S2."), (False, "Then 2S1 → S2.")])
def test_doubtful_fix_reported(clear_only, out):
    got, (finding,) = run_checkers("Then S1 → S2.", ["element_balance"], "", clear_only=clear_only)
    assert got == out
    assert finding["note"] == ("left as written: S1 has an explicit count of 1 (an index or a label); "
                               "rebalanced: 2S1 → S2" if clear_only else "rebalanced")


@pytest.mark.anyio
@pytest.mark.parametrize("keep", [True, False])
async def test_task_labels_reach_the_checker(cfg, fake, knowledge, keep):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    cfg.verifier.keep_quotes = keep
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content("So S5 → S6.")]]
    task = "Order the steps.\nS4. Mix.\nS5. Heat.\nS6. Filter."
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run([{"role": "user", "content": task}])]
    assert next(i["content"] for i in items if "content" in i) == "So S5 → S6."


# --- quotations of the task (c3) ------------------------------------------------------------------------

EQ_TASK = "The lab report gives Fe₂O₃ + CO → Fe + CO₂ for the furnace step. Audit it."
EQ_DRAFT = "The report's equation Fe2O3 + CO → Fe + CO2 is not balanced: one Fe on the right, two on the left."
AUDIT_TASK = "Audit the company profile.\nS3. Harbour Instruments Ltd was founded in 1994.\nS4. It has 120 staff."


def test_quoted_runs():
    task = "The report gives “Fe₂O₃ + CO → Fe + CO₂” for sodium benzoate (C₆H₅COONa) and H2 + O2 → H2O."
    text = "Its **Fe2O3 + CO → Fe + CO2** is wrong; sodium benzoate is C6H5COONa; H2 + O2 → H2O too."
    mask = quoted(text, task)

    def marks(part):
        at = text.index(part)
        return mask[at : at + len(part)]

    assert all(marks("Fe2O3 + CO → Fe + CO2"))  # subscripts, emphasis and quote marks ignored
    assert not any(marks("It")) and not any(marks("is wrong"))  # ("s " is shared too: "gives Fe…")
    for short in ("sodium benzoate", "C6H5COONa", "H2 + O2 → H2O"):  # a name, a formula, a short equation
        assert not any(marks(short))
    assert not any(quoted(text, ""))


@pytest.mark.parametrize("task, draft, fixed", [
    (EQ_TASK, EQ_DRAFT, None),  # quoted from the task: reported, left as written
    ("Audit the furnace step of the lab report.", EQ_DRAFT, "Fe2O3 + 3CO → 2Fe + 3CO2"),  # the answer's own
    ("", EQ_DRAFT, "Fe2O3 + 3CO → 2Fe + 3CO2"),  # keep_quotes off
    ("Explain H2 + O2 → H2O.", "In a flame, H2 + O2 → H2O releases heat.", "2H2 + O2 → 2H2O"),  # too short
])
def test_quoted_equation_kept(task, draft, fixed):
    out, (finding,) = run_checkers(draft, ["element_balance"], task)
    assert finding["fixed"] == fixed
    if fixed:
        assert out == draft.replace(finding["text"], fixed) and finding["note"] == "rebalanced"
    else:
        assert out == draft
        assert finding["note"] == "quoted from the task, left as written; rebalanced: Fe2O3 + 3CO → 2Fe + 3CO2"


@pytest.mark.parametrize("keep", [True, False])
def test_quoted_equation_kept_in_the_answer(cfg, fake, knowledge, keep):
    cfg.verifier.checkers = ["element_balance"]  # off in the shipped config (D-051)
    cfg.verifier.keep_quotes = keep
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(EQ_DRAFT)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c, [{"role": "user", "content": EQ_TASK}])
    assert answer(r) == (EQ_DRAFT if keep else EQ_DRAFT.replace("Fe2O3 + CO → Fe + CO2", "Fe2O3 + 3CO → 2Fe + 3CO2"))
    assert ("quoted from the task, left as written" in reasoning_text(r)) is keep


@pytest.mark.parametrize("keep", [True, False])
def test_restated_claim_not_judged(cfg, fake, knowledge, keep):
    cfg.verifier.keep_quotes = keep
    cfg.verifier.judge_minimal_edits = False  # this switch alone (S1 does not state 1987: minimal edits would refuse)
    draft = "**S3. Harbour Instruments Ltd was founded in 1994.** ✗ WRONG [S1]\nEthanol is blue [S1].\n"
    verdicts = "C1: contradicts S1 | Harbour Instruments Ltd was founded in 1987.\nC2: contradicts S1 | Ethanol is colorless."
    fake.scripts = [SEARCH_ETHANOL, [content(draft)], [content(verdicts)]]
    with TestClient(create_app(cfg, fake.client(cfg.model_backend), knowledge)) as c:
        r = chat(c, [{"role": "user", "content": AUDIT_TASK}])
    user = fake.bodies[2]["messages"][1]["content"]
    if keep:  # the label and the verdict mark stay; the answer's own claim is still judged
        assert user.endswith("Claims:\nC2: Ethanol is blue.")
        assert answer(r) == "**S3. Harbour Instruments Ltd was founded in 1994.** ✗ WRONG\nEthanol is colorless."
        assert "C1 unverified (quoted from the task: not checked)" in reasoning_text(r)
    else:
        assert "C1: Harbour Instruments Ltd was founded in 1994. ✗ WRONG" in user
        assert answer(r) == "**S3. Harbour Instruments Ltd was founded in 1987.\nEthanol is colorless."


QUOTING = ("**S3. Harbour Instruments Ltd was founded in 1994.** ✗ WRONG: the register gives 1987.\n"
           "The report is 1994 − 1987 = 7 years off, so the gap is about 9 years.")


@pytest.mark.anyio
@pytest.mark.parametrize("keep", [True, False])
async def test_review_fix_on_a_quote_skipped(cfg, fake, knowledge, keep):
    cfg.verifier.keep_quotes = keep
    reply = ("OLD: founded in 1994\nNEW: founded in 1987\nCONFLICT: the register gives 1987\nWHY: w\n"
             "OLD: about 9 years\nNEW: about 7 years\nCONFLICT: 1994 − 1987 = 7\nWHY: w")
    text, steps = await review(cfg, fake, knowledge, reply, QUOTING, AUDIT_TASK)
    own = QUOTING.replace("about 9", "about 7")  # the answer's own text: fixed either way
    assert text == (own if keep else own.replace("founded in 1994", "founded in 1987"))
    assert ("skipped 'founded in 1994' (quoted from the task)" in steps) is keep


COST_TASK = "The report computes the batch cost as 12 × 45 = 560 euros. Check it."
COST_DRAFT = "The report's 12 × 45 = 560 euros is wrong."


@pytest.mark.parametrize("task, kept", [
    (COST_TASK, True),  # quoted from the task: left as written, listed with a note
    ("Check the batch cost of 12 crates at 45 euros.", False),  # the answer's own product: fixed
    ("Is 12 × 45 = 560?", False),  # shared, but shorter than a quotation
    ("", False),  # keep_quotes off
])
def test_quoted_wrong_product(task, kept):
    out, (fix,), checked = fix_arithmetic(COST_DRAFT, 0.005, task=task)
    assert checked == 1 and out == (COST_DRAFT if kept else COST_DRAFT.replace("560", "540"))
    assert fix == {"expression": "12 * 45", "stated": "560", "fixed": "540"} | (
        {"note": "quoted from the task, left as written"} if kept else {})


@pytest.mark.anyio
async def test_quoted_wrong_product_only_in_the_trace(cfg, fake, knowledge):
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(COST_DRAFT)]]
    question = [{"role": "user", "content": COST_TASK}]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(question)]
    assert next(i["content"] for i in items if "content" in i) == COST_DRAFT
    assert next(i["verification"] for i in items if "verification" in i)["arithmetic"] == []
    steps = "".join(i.get("reasoning_content", "") for i in items)
    assert "1 calculation recomputed, 0 fixed\n- 12 * 45 = 560: quoted from the task, left as written (would be 540)" in steps


# --- reference values over literature ----------------------------------------------------------------


def article(title, infobox, lead="It is a fixture lead."):
    return ArticleRecord(title, title, f"{title} {lead}", infobox, "", 1.0, ["chemistry"],
                         Citation("wiki", "w.zim", "1", "CC BY-SA", {"path": title}, f"https://wiki/{title}"))


def literature(title, text):
    return PassageRecord(title, "Section", title, text, 1.0, ["chemistry"], "Wikipedia Chemistry",
                         Citation("lit", "l.zim", "1", "CC BY-SA", {"path": title, "passage": 1}, f"https://lit/{title}"))


WATER = article("Water", "Critical point: 647.096 K, 22.064 MPa, 322 kg/m³\nDensity: 997 kg/m³")
PHASE = literature("Phase diagram", "The critical point of water is at 647 K and 22.064 MPa, density 356 kg/m³.")
GADOLINIUM = article("Gadolinium", "Melting point: 1585 K\nCurie point: 293.4 K")
FERRO = literature("Ferromagnetism", "Gadolinium has a Curie temperature of 289 K.")


def retrieved(*records):
    s = Sources()
    for r in records:
        s.add("text", r, r.passage("", 1500))
    return s


def supported_by(text, *ids):
    c = claim(text)
    c.outcome, c.ids = SUPPORTED, list(ids)
    return c


def test_sources_know_literature():
    s = retrieved(WATER, PHASE)
    assert [x.literature for x in s.items] == [False, True]


@pytest.mark.parametrize("records, text, expected", [
    ((WATER, PHASE), "The critical density of water is 356 kg/m³ [S2].", "356 kg/m3, but reference S1 gives 322 kg/m3"),
    ((GADOLINIUM, FERRO), "Gadolinium has a Curie temperature of 289 K [S2].", "289 K, but reference S1 gives 293.4 K"),
    ((FERRO, GADOLINIUM), "Gadolinium has a Curie temperature of 289 K [S1].", "reference S2 gives 293.4 K"),  # uncited
])
def test_literature_value_against_a_reference(records, text, expected):
    lit = next(x.id for x in retrieved(*records).items if x.literature)
    assert expected in reference_conflict(supported_by(text, lit), retrieved(*records), 0.001)


@pytest.mark.parametrize("records, text, ids", [
    ((WATER, PHASE), "The critical density of water is 322 kg/m³ [S2].", ["S2"]),  # the reference agrees
    ((WATER, PHASE), "The critical density of water is 0.356 g/cm³ [S2].", ["S2"]),  # another unit: not compared
    ((article("Water", "Density: 997 kg/m³"), PHASE), "The critical density of water is 356 kg/m³ [S2].", ["S2"]),
    ((WATER, PHASE), "The critical density of carbon dioxide is 468 kg/m³ [S2].", ["S2"]),  # other words
    ((GADOLINIUM, FERRO), "Gadolinium is ferromagnetic below 289 K [S2].", ["S2"]),  # words name no reference line
    ((WATER, PHASE), "The critical density of water is 356 kg/m³ [S1][S2].", ["S1", "S2"]),  # reference support
    ((WATER, article("Steam", "Density: 0.6 kg/m³")), "The critical density of water is 356 kg/m³ [S2].", ["S2"]),  # base
])
def test_no_conflict(records, text, ids):
    assert reference_conflict(supported_by(text, *ids), retrieved(*records), 0.001) == ""


async def verify(cfg, fake, knowledge, draft, sources, judge):
    fake.scripts = [[content(judge)]]
    items = [i async for i in Verifier(cfg, fake.client(cfg.model_backend), knowledge).verify("q", draft, sources)]
    return items[-1], "".join(i.get("reasoning_content", "") for i in items[:-1])


@pytest.mark.anyio
@pytest.mark.parametrize("on", [True, False])
async def test_literature_only_support_unverified(cfg, fake, knowledge, on):
    cfg.verifier.reference_over_literature = on
    draft = "The critical density of water is 356 kg/m³ [S2]."
    result, steps = await verify(cfg, fake, knowledge, draft, retrieved(WATER, PHASE), "C1: supports S2")
    c = result.claims[0]
    assert result.answer == "The critical density of water is 356 kg/m³."  # plain answer: nothing rewritten
    if on:
        assert (c.outcome, c.ids) == (UNVERIFIED, [])
        assert "C1 unverified (only literature supports 356 kg/m3, but reference S1 gives 322 kg/m3)" in steps
    else:
        assert (c.outcome, c.ids) == (SUPPORTED, ["S2"]) and "only literature" not in steps


@pytest.mark.anyio
async def test_a_reference_against_a_quoted_literature_support_is_a_contradiction(cfg, fake, knowledge):
    cfg.verifier.support_quotes = True
    draft = "The critical density of water is 356 kg/m³ [S2]."
    result, _ = await verify(cfg, fake, knowledge, draft, retrieved(WATER, PHASE),
                             'C1: supports S2 | "at 647 K and 22.064 MPa, density 356 kg/m³"')
    c = result.claims[0]
    assert (c.outcome, c.ids, c.status) == (UNVERIFIED, [], "contradicted")  # the quote is there; the reference says 322
    assert result.report()["statuses"]["contradicted"] == 1


@pytest.mark.parametrize("task, line", [
    (COST_TASK, "A1: 560 euros"),  # the wrong product is quoted, not fixed: the answer line keeps it
    ("Check the batch cost of 12 crates at 45 euros.", "A1: 540 euros"),  # the answer's own product: follows
])
def test_quoted_wrong_product_keeps_the_answer_line(task, line):
    out, fixes, _ = fix_arithmetic(f"{COST_DRAFT}\nA1: 560 euros", 0.005, task=task)
    assert fix_answer_lines(out, fixes)[0].endswith(line)


@pytest.mark.anyio
async def test_quoted_wrong_product_answer_line_in_the_loop(cfg, fake, knowledge):
    fake.chunks = [content("C1: not_said")]
    fake.scripts = [[content(f"{COST_DRAFT}\n\nA1: 560 euros")]]
    question = [{"role": "user", "content": COST_TASK}]
    items = [i async for i in Agent(cfg, fake.client(cfg.model_backend), knowledge).run(question)]
    assert next(i["content"] for i in items if "content" in i) == f"{COST_DRAFT}\n\nA1: 560 euros"
    assert next(i["verification"] for i in items if "verification" in i)["arithmetic"] == []


# --- table rows as claims (verifier.claims_in_tables) ------------------------------------------------

REAGENTS = "| Reagent | Amount | Role |\n|---|---|---|\n| Acetic anhydride | 5 mL | acetylating agent |\n"


def test_a_table_row_with_a_value_is_one_claim():
    [c] = split_claims(REAGENTS, tables=True)  # not the header, not the line of dashes
    assert REAGENTS[c.start : c.end] == c.text == "Acetic anhydride | 5 mL | acetylating agent"
    assert c.read == c.said == "Reagent: Acetic anhydride; Amount: 5 mL; Role: acetylating agent"
    assert split_claims(REAGENTS) == []  # switched off: no line that starts with | is a claim


def test_rows_that_say_nothing_checkable_are_no_claims():
    draft = "| Step | Temperature | Time |\n|:--|:-:|--:|\n| — | — | — |\n| Stir well | | |\n| Step 2 | | 15 min |\n"
    assert [c.read for c in split_claims(draft, tables=True)] == ["Step: Step 2; Time: 15 min"]  # an empty cell


def test_a_table_without_a_header():
    draft = "| Ethanol boils at 78 °C [S1] |\n| Water | 100 °C |\n| ok | fine |\n"
    assert [(c.read, c.cites) for c in split_claims(draft, tables=True)] == [
        ("Ethanol boils at 78 °C [S1]", ["S1"]), ("Water; 100 °C", [])]


def test_sentences_and_their_context_do_not_change_with_tables():
    draft = f"## Reagents\nYou need these three.\n\n{REAGENTS}\nHeat the flask to 80 °C [S1]. Stir it slowly.\n"
    off, on = split_claims(draft, context=160), split_claims(draft, context=160, tables=True)
    assert [(c.text, c.context) for c in on if not c.read] == [(c.text, c.context) for c in off]
    assert [c.context for c in on if c.read] == ["under: Reagents; after: You need these three."]


BOILING = "| Compound | Molar mass | Boiling point |\n|---|---|---|\n| Ethanol | 46.07 g/mol | 87 °C [S1] |\n"
BOILING_PASSAGE = "Ethanol is a substance.\nMolar mass: 46.07 g/mol\nBoiling point: 78.23 °C"


@pytest.mark.parametrize("correction, fixed, why", [
    ("Compound: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 78.23 °C",  # one term, in its cell
     "Ethanol | 46.07 g/mol | 78.23 °C [S1]", ""),
    ("Compound: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 78.23 °C; Density: 0.789 g/mL", None,
     "not a minimal edit: adds"),  # a cell more
    ("Ethanol boils at 78.23 °C.", None, "not a minimal edit: drops"),  # a sentence: the cells are gone
    ("| Ethanol | 46.07 g/mol | 78.23 °C |", None, "not a minimal edit: drops"),  # the row without its headers
    ("Substance: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 78.23 °C", None,
     "it does not stay inside the row's cells"),  # a header changed
])
def test_a_row_is_corrected_only_inside_its_cells(correction, fixed, why):
    c = split_claims(BOILING, tables=True)[0]
    out, said = correction_of(c, correction, BOILING_PASSAGE)
    assert out == fixed and said.startswith(why)


ETHANOL_ARTICLE = article("Ethanol", "Molar mass: 46.07 g/mol\nBoiling point: 78.23 °C")


async def judged_table(cfg, fake, knowledge, draft, judge, question="q", record=ETHANOL_ARTICLE):
    cfg.verifier.claims_in_tables = True
    fake.scripts = [[content(judge)]]
    items = [i async for i in Verifier(cfg, fake.client(cfg.model_backend), knowledge).verify(
        question, draft, retrieved(record))]
    return items[-1], "".join(i.get("reasoning_content", "") for i in items[:-1])


@pytest.mark.anyio
async def test_a_wrong_value_in_a_cell_is_corrected_in_the_cell(cfg, fake, knowledge):
    cfg.verifier.record_check = False  # the judge's correction (the record's is below)
    result, _ = await judged_table(cfg, fake, knowledge, BOILING,
                                   "C1: contradicts S1 | Compound: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 78.23 °C")
    assert result.answer == BOILING.replace("87 °C [S1]", "78.23 °C").rstrip()  # one term changed, the cells kept
    user = fake.bodies[0]["messages"][1]["content"]
    assert "C1: Compound: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 87 °C" in user  # the row as read
    assert result.judge_calls[0]["claims"][0]["text"] == "Compound: Ethanol; Molar mass: 46.07 g/mol; Boiling point: 87 °C"


@pytest.mark.anyio
async def test_a_record_corrects_a_cell(cfg, fake, knowledge):
    draft = "| Compound | Molar mass |\n|---|---|\n| Ethanol | 64.07 g/mol [S1] |\n"
    result, _ = await judged_table(cfg, fake, knowledge, draft, "", record=ETHANOL_C)
    assert result.claims[0].outcome == CORRECTED and fake.bodies == []  # settled in code, no judge call
    assert result.answer == "| Compound | Molar mass |\n|---|---|\n| Ethanol | 46.07 g/mol |"


@pytest.mark.anyio
@pytest.mark.parametrize("judge, note", [
    ("C1: contradicts S1 | Ethanol boils at 78.23 °C.", "correction not applied (not a minimal edit"),  # a sentence
    ("C1: contradicts S1", "no correction: kept"),  # a sentence would be removed, a row is not
])
async def test_a_row_is_never_removed(cfg, fake, knowledge, judge, note):
    cfg.verifier.record_check, cfg.verifier.keep_uncorrected = False, False
    result, steps = await judged_table(cfg, fake, knowledge, BOILING, judge)
    assert result.claims[0].outcome == UNVERIFIED and note in steps
    assert result.answer == BOILING.replace(" [S1]", "").rstrip()  # the row as written


@pytest.mark.anyio
async def test_a_row_of_the_request_is_not_checked(cfg, fake, knowledge):
    result, steps = await judged_table(cfg, fake, knowledge, BOILING, "", question=f"Is my table right?\n{BOILING}")
    assert result.claims[0].note == "quoted from the task: not checked" and fake.bodies == []
