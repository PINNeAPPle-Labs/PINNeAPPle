"""Text to a study document: what is read, what is refused, and what is never invented.

Every test here is about provenance. A number the sentence gives either lands in a named field or is recorded as
``unused`` with its quote; a field the sentence does not touch keeps the template's value and says ``"template"``. A
sentence the library has no template for is refused with the ones that exist, not answered with a guess.
"""
from __future__ import annotations

import pytest

from pinneapple_analysis.design_study import templates
from pinneapple_analysis.design_study.text import STATED, TEMPLATE, study_from_text, template_for


def test_a_sentence_about_a_wing_opens_the_wing_template() -> None:
    draft = study_from_text("Minimise the drag of the wing, keeping the mass within 5 % of the reference")
    assert draft.template == "wing_vlm"
    assert draft.study.kind == "optimize"
    assert draft.study.evaluator.tool == "vlm.wing_planform"


def test_portuguese_finds_the_template_too() -> None:
    assert template_for("Reduzir a resistência térmica do dissipador") == "heatsink"
    assert template_for("Estudar a placa com PINN, informed by the heat equation") == "slab_pinn"
    assert template_for("Minha malha própria em STL, com FFD") == "stl_ffd_morph"


def test_a_sentence_that_fits_two_templates_is_refused_rather_than_guessed() -> None:
    with pytest.raises(ValueError, match="fits more than one template"):
        template_for("compare the wing with the heatsink")


def test_a_sentence_with_no_template_is_refused_with_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="names no study this library has a template for"):
        study_from_text("quero estudar o meu projeto")


def test_an_empty_sentence_describes_nothing() -> None:
    with pytest.raises(ValueError, match="empty sentence"):
        study_from_text("   ")


def test_a_percentage_binds_to_the_output_it_follows_and_not_to_an_earlier_one() -> None:
    """'the drag of the wing, keeping the mass within 5 %' bounds the mass; the drag is 50 characters earlier."""
    draft = study_from_text("Minimise the drag of the wing, keeping the mass within 5 % of the reference")
    limits = {limit.output: limit for limit in draft.study.constraints}
    assert limits["mass_kg"].upper_frac_of_baseline == pytest.approx(1.05)
    assert limits["mass_kg"].lower_frac_of_baseline is None
    assert "cd" not in limits
    assert draft.provenance["constraints"] == STATED


def test_less_flips_the_bound() -> None:
    """'at least 10 % less mass' is a lighter part, not a heavier one: 0.9 of the baseline, not 1.1."""
    draft = study_from_text("At least 10 % less mass on the cantilever beam, same stiffness")
    limit = next(c for c in draft.study.constraints if c.output == "mass_kg")
    assert limit.upper_frac_of_baseline == pytest.approx(0.9)
    assert limit.lower_frac_of_baseline is None


def test_more_bounds_the_other_side() -> None:
    draft = study_from_text("Um dissipador com 3 % mais massa")
    limit = next(c for c in draft.study.constraints if c.output == "mass_kg")
    assert limit.lower_frac_of_baseline == pytest.approx(1.03)


def test_a_speed_lands_in_the_condition_it_names() -> None:
    draft = study_from_text("maximise downforce on the f1 car at 30 m/s")
    assert draft.study.evaluator.conditions["speed_m_s"] == pytest.approx(30.0)
    assert draft.provenance["evaluator"] == STATED
    reading = next(r for r in draft.readings if r.unit == "m/s")
    assert reading.used_as == "conditions[speed_m_s]"


def test_a_unit_only_one_condition_is_in_binds_even_without_its_word() -> None:
    """The sentence says 'at 30 m/s' and never says 'speed': the only m/s condition is unambiguous, so it binds."""
    draft = study_from_text("o carro de corrida a 30 m/s")
    assert draft.study.evaluator.conditions["speed_m_s"] == pytest.approx(30.0)


def test_a_unit_three_conditions_end_in_binds_nothing() -> None:
    """'0.2 m' could be the duct width, the length or the base thickness: the draft records it and says why not."""
    draft = study_from_text("um dissipador com 0.2 m")
    reading = next(r for r in draft.readings if r.unit == "m")
    assert reading.used_as == "unused"
    assert any("matched no condition" in note for note in draft.notes)
    assert draft.study.evaluator.conditions["width_m"] == pytest.approx(0.1)


def test_a_number_no_condition_can_take_is_kept_with_its_quote() -> None:
    draft = study_from_text("analisar um slab de 0.5 K")
    reading = next(r for r in draft.readings if r.unit == "K")
    assert reading.used_as == "unused" and reading.quote == "0.5 K"
    assert reading.describe().endswith("unused")


def test_nothing_the_sentence_did_not_state_is_claimed_as_stated() -> None:
    draft = study_from_text("Minimise the drag of the wing")
    assert draft.provenance["budget"] == TEMPLATE
    assert draft.provenance["verifier"] == TEMPLATE
    assert draft.provenance["objectives"] == TEMPLATE
    assert draft.study.budget == templates.load_template("wing_vlm").budget


def test_a_sense_word_replaces_the_template_objectives_and_says_so() -> None:
    """'maximise the lift coefficient' is a different study from the template's drag-and-mass front."""
    draft = study_from_text("Maximise the lift coefficient of the wing")
    assert [(o.output, o.sense) for o in draft.study.objectives] == [("cl", "max")]
    assert draft.provenance["objectives"] == STATED
    assert any("objectives are replaced" in note for note in draft.notes)


def test_a_sentence_that_agrees_with_the_template_leaves_its_objectives_alone() -> None:
    """'minimise the drag' is what the wing template already asks: the mass objective is not dropped for it."""
    draft = study_from_text("Minimise the drag of the wing")
    assert [(o.output, o.sense) for o in draft.study.objectives] == [("cd", "min"), ("mass_kg", "min")]
    assert draft.provenance["objectives"] == TEMPLATE
    assert any("already asks for" in note for note in draft.notes)


def test_the_sentence_is_kept_as_written() -> None:
    sentence = "Reduzir o arrasto da asa mantendo a massa dentro de 5 % da referência"
    draft = study_from_text(sentence)
    assert draft.study.statement == sentence
    assert draft.study.metadata["sentence"] == sentence
    assert draft.provenance["statement"] == STATED


def test_the_draft_is_a_valid_study_that_round_trips() -> None:
    draft = study_from_text("Minimise the drag of the wing, keeping the mass within 5 % of the reference")
    from pinneapple_analysis.design_study import DesignStudy
    again = DesignStudy.from_json(draft.study.to_json())
    assert again.to_dict() == draft.study.to_dict()


def test_the_describe_carries_the_provenance_and_the_unused_numbers() -> None:
    described = study_from_text("analisar um slab de 0.5 K").describe()
    assert described["template"] == "slab_pinn"
    assert described["provenance"]["base"] == TEMPLATE
    assert described["unused"] and "0.5 K" in described["unused"][0]
    assert described["study"]["schema"] == "pinneapple-design-study/v1"


def test_naming_the_template_overrides_the_words() -> None:
    """'drag' alone fits nothing; with template= it is a wing study."""
    with pytest.raises(ValueError, match="names no study"):
        study_from_text("cut the drag by 5 %")
    draft = study_from_text("cut the drag by 5 %", template="wing_vlm")
    assert draft.template == "wing_vlm"
    limit = next(c for c in draft.study.constraints if c.output == "cd")
    assert limit.upper_frac_of_baseline == pytest.approx(0.95)
