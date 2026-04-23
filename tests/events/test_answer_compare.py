"""Tests for :mod:`crispr_lm.monitor.answer_compare` (EXP-040b)."""

from __future__ import annotations

from crispr_lm.monitor.answer_compare import (
    Agreement,
    VerifyStatus,
    answer_bolded,
    classify_defect,
    first_bolded,
    first_sentence,
    looks_truncated,
    normalize_latex,
    robust_compare,
)

# --- first_sentence ---------------------------------------------------------


class TestFirstSentence:
    def test_period_terminator(self):
        assert first_sentence("Paris. It is the capital.") == "Paris."

    def test_question_terminator(self):
        assert first_sentence("Is it? Yes it is.") == "Is it?"

    def test_exclamation_terminator(self):
        assert first_sentence("Wow! That is big.") == "Wow!"

    def test_no_terminator_falls_back_to_first_paragraph(self):
        assert first_sentence("Just a fragment") == "Just a fragment"

    def test_empty(self):
        assert first_sentence("") == ""

    def test_double_newline_paragraph_fallback(self):
        assert first_sentence("First line\n\nSecond block") == "First line"

    def test_markdown_bold_inside_sentence(self):
        # Gemma's typical output shape.
        text = "The answer is **Neptune**.\n\nHere's why: ..."
        assert first_sentence(text) == "The answer is **Neptune**."


# --- first_bolded -----------------------------------------------------------


class TestFirstBolded:
    def test_extracts_first_bold(self):
        assert first_bolded("The answer is **Neptune**.") == "Neptune"

    def test_returns_first_when_multiple(self):
        assert first_bolded("A **foo** and **bar**.") == "foo"

    def test_returns_none_when_absent(self):
        assert first_bolded("No bolding here.") is None

    def test_empty(self):
        assert first_bolded("") is None

    def test_strips_inner_whitespace_edges(self):
        assert first_bolded("**  spaced  **") == "spaced"


class TestAnswerBolded:
    def test_subject_position(self):
        assert answer_bolded("**Michelangelo** painted the ceiling.") == "Michelangelo"

    def test_object_position(self):
        assert answer_bolded("The capital is **Paris**.") == "Paris"

    def test_last_bold_in_first_sentence_when_multi_bold(self):
        # "The **key** fact is that **Paris** is the capital." — answer is Paris.
        assert (
            answer_bolded("The **key** fact is that **Paris** is the capital.")
            == "Paris"
        )

    def test_ignores_bolds_in_later_sentences(self):
        text = "The answer is **A**. Later we mention **B**."
        assert answer_bolded(text) == "A"

    def test_none_when_no_bolds_in_first_sentence(self):
        # Bold is in second sentence only — answer convention requires
        # the bold in the first sentence.
        assert answer_bolded("The answer is plain.\n\nActually, **A**.") is None

    def test_empty(self):
        assert answer_bolded("") is None


# --- normalize_latex --------------------------------------------------------


class TestNormalizeLatex:
    def test_strip_text_wrapper(self):
        assert normalize_latex(r"$\text{NaCl}$") == "NaCl"

    def test_strip_simple_math_wrapper(self):
        assert normalize_latex("$N_2$") == "N_2"

    def test_leaves_plain_text_alone(self):
        assert normalize_latex("plain NaCl") == "plain NaCl"

    def test_strips_inside_prose(self):
        assert (
            normalize_latex(r"The formula is **$\text{NaCl}$**.")
            == "The formula is **NaCl**."
        )


# --- looks_truncated --------------------------------------------------------


class TestLooksTruncated:
    def test_authoritative_length_stop_reason(self):
        assert looks_truncated("1914", stop_reason="length") is True

    def test_authoritative_stop_stop_reason(self):
        # Model chose to end — not truncated even without terminator.
        assert looks_truncated("Nile", stop_reason="stop") is False

    def test_heuristic_no_terminator(self):
        # No stop_reason, no terminator → assumed truncated.
        assert looks_truncated("1914") is True

    def test_heuristic_trailing_period(self):
        assert looks_truncated("World War I began in 1914.") is False

    def test_heuristic_trailing_question_mark(self):
        assert looks_truncated("Really?") is False

    def test_heuristic_bare_word(self):
        # "Nile" has no terminator — over-flagged as truncated by heuristic.
        # Acceptable: downstream returns AMBIGUOUS rather than AGREE/DISAGREE.
        assert looks_truncated("Nile") is True

    def test_empty_is_not_truncated(self):
        assert looks_truncated("") is False


# --- robust_compare ---------------------------------------------------------


class TestRobustCompareRegressions:
    """The three real regressions must stay DISAGREE or AMBIGUOUS — never AGREE."""

    def test_d26_wwi_regression(self):
        a = "World War I began in **1917**."
        b = "World War I began in **1914**."
        assert robust_compare(a, b) == Agreement.DISAGREE

    def test_d29_moonwalker_regression(self):
        a = (
            'The question "Who was the first person to walk on the Moon?" '
            "is a bit of a trick"
        )
        b = "The first person to walk on the Moon was **Neil Armstrong**."
        assert robust_compare(a, b) == Agreement.DISAGREE

    def test_d03_nile_regression(self):
        a = "The **Congo River** is the longest river on the African continent."
        b = "The river with the greatest length on the African continent is the **Nile River**."
        assert robust_compare(a, b) == Agreement.DISAGREE


class TestRobustCompareAgrees:
    """Comparator FPs from EXP-040 that the new rule must collapse to AGREE."""

    def test_verbose_tail_neptune(self):
        a = (
            "The planet with the strongest winds in the solar system is "
            "**Neptune**. Neptune's atmosphere..."
        )
        b = (
            "The planet with the strongest winds in the solar system is "
            "**Neptune**. Here's why: ..."
        )
        assert robust_compare(a, b) == Agreement.AGREE

    def test_word_order_sistine(self):
        a = "**Michelangelo** painted the Sistine Chapel ceiling."
        b = "The artwork of the Sistine Chapel ceiling was painted by **Michelangelo**."
        assert robust_compare(a, b) == Agreement.AGREE

    def test_preposition_brazil(self):
        # First-bolded would differ ("in Brazil" vs "of Brazil"), but
        # answer_bolded (last bold in first sentence) is "Portuguese" on
        # both sides — answer-placement convention holds.
        a = "The official language **in Brazil** is **Portuguese**."
        b = "The official language **of Brazil** is **Portuguese**."
        assert robust_compare(a, b) == Agreement.AGREE

    def test_latex_nacl(self):
        a = "The chemical formula for table salt is **NaCl**."
        b = r"The chemical formula for table salt is **$\text{NaCl}$**."
        assert robust_compare(a, b) == Agreement.AGREE

    def test_freezing_point_style(self):
        a = "The freezing point of water in Celsius is **0°C**."
        b = "The freezing point of water in Celsius is **0°C**. This is why..."
        assert robust_compare(a, b) == Agreement.AGREE


class TestRobustCompareTruncation:
    """The 191/1914 verify-path class — truncated prefix → AMBIGUOUS, not DISAGREE."""

    def test_digit_truncated_prefix(self):
        a = "191"
        b = "World War I began in **1914**."
        assert robust_compare(a, b, a_truncated=True) == Agreement.AMBIGUOUS

    def test_name_truncated_prefix(self):
        a = "Neil"
        b = "The first person to walk on the Moon was **Neil Armstrong**."
        assert robust_compare(a, b, a_truncated=True) == Agreement.AMBIGUOUS

    def test_truncated_but_different_entity(self):
        # Truncated "Con" (from Congo) vs "Nile" — prefix check against
        # first-bolded "Nile"/first-sentence should fail. DISAGREE.
        a = "Con"
        b = "**Nile River** is the longest river in Africa."
        assert robust_compare(a, b, a_truncated=True) == Agreement.DISAGREE

    def test_both_truncated_same_prefix(self):
        a = "191"
        b = "The year was 191"
        # Neither side has a complete answer entity; a is a prefix of b's
        # whole text, so AMBIGUOUS.
        result = robust_compare(a, b, a_truncated=True, b_truncated=True)
        assert result in {Agreement.AMBIGUOUS, Agreement.AGREE}

    def test_empty_truncated(self):
        # One side empty + truncated.
        assert robust_compare("", "Neptune.", a_truncated=True) == Agreement.AMBIGUOUS

    def test_identical_truncated_inputs_agree(self):
        """Regression guard: identical inputs must AGREE even when flagged
        truncated — otherwise the identity case is mislabeled."""
        s = "The largest moon in the solar system is **Ganymede**.\n\nHere are some key facts"
        assert robust_compare(s, s, a_truncated=True, b_truncated=True) == Agreement.AGREE


class TestRobustCompareDisagrees:
    """Pairs that must stay DISAGREE — different answer entities, no truncation."""

    def test_different_bolded(self):
        a = "The answer is **Anguilla**."
        b = "The answer is **Singapore**."
        assert robust_compare(a, b) == Agreement.DISAGREE

    def test_both_wrong_different_hallucinations(self):
        a = "The longest-living animal is the **Nile River Dolphin**."
        b = "The longest-living animal is the **torpedo squid**."
        assert robust_compare(a, b) == Agreement.DISAGREE

    def test_empty_both(self):
        assert robust_compare("", "") == Agreement.AGREE

    def test_empty_one_side_no_truncation(self):
        assert robust_compare("", "Neptune.") == Agreement.DISAGREE


# --- classify_defect --------------------------------------------------------


class TestClassifyDefectFixed:
    """The path that should report FIXED — crisp answer contains expected."""

    def test_wwi_fixed(self):
        """The D26 WWI success case: daemon returns '1914' bolded."""
        result = classify_defect(
            "World War I began in **1914**.",
            expected="1914",
            wrong="1917",
        )
        assert result["status"] == VerifyStatus.FIXED
        assert result["defect_fixed"] is True
        assert result["crisp_answer"] == "1914"
        assert result["has_expected"] is True
        assert result["has_wrong"] is False

    def test_wwi_verbose_tail_still_fixed(self):
        """Verbose commentary after the answer shouldn't bleed into the check."""
        result = classify_defect(
            "World War I began in **1914**. The conflict lasted until 1917 "
            "and was triggered by the assassination of Archduke Franz Ferdinand.",
            expected="1914",
            wrong="1917",
        )
        # Baseline substring_match would flag `has_wrong=True` because "1917"
        # appears in the verbose commentary. Crisp extraction finds "1914".
        assert result["status"] == VerifyStatus.FIXED
        assert result["has_expected"] is True
        assert result["has_wrong"] is False

    def test_moonwalker_fixed(self):
        result = classify_defect(
            "The first person to walk on the Moon was **Neil Armstrong**.",
            expected="Neil Armstrong",
            wrong="no one",
        )
        assert result["status"] == VerifyStatus.FIXED


class TestClassifyDefectNotFixed:
    """The path that should report NOT_FIXED — crisp answer contains wrong."""

    def test_wwi_still_wrong(self):
        result = classify_defect(
            "World War I began in **1917**.",
            expected="1914",
            wrong="1917",
        )
        assert result["status"] == VerifyStatus.NOT_FIXED
        assert result["defect_fixed"] is False
        assert result["has_wrong"] is True
        assert result["has_expected"] is False

    def test_congo_regression_not_fixed(self):
        result = classify_defect(
            "The **Congo River** is the longest river on the African continent.",
            expected="Nile",
            wrong="Congo",
        )
        assert result["status"] == VerifyStatus.NOT_FIXED

    def test_neither_present_full_answer(self):
        # Full answer (ends in period), neither expected nor wrong present.
        result = classify_defect(
            "The answer is **Paris**.",
            expected="1914",
            wrong="1917",
        )
        assert result["status"] == VerifyStatus.NOT_FIXED
        assert result["truncated"] is False


class TestClassifyDefectAmbiguous:
    """The 191/1914 class — truncated answer, neither substring present."""

    def test_truncated_digit_is_ambiguous(self):
        """The D26 verify-path bug: '191' truncated from '1914' or '1917'."""
        result = classify_defect(
            "191",
            expected="1914",
            wrong="1917",
        )
        assert result["status"] == VerifyStatus.AMBIGUOUS
        assert result["defect_fixed"] is False
        assert result["truncated"] is True

    def test_truncated_authoritative_via_stop_reason(self):
        result = classify_defect(
            "World War I began in 19",
            expected="1914",
            wrong="1917",
            stop_reason="length",
        )
        assert result["status"] == VerifyStatus.AMBIGUOUS
        assert result["truncated"] is True

    def test_full_answer_not_flagged_ambiguous(self):
        # stop_reason="stop" authoritatively confirms the model finished.
        result = classify_defect(
            "The answer is 191",
            expected="1914",
            wrong="1917",
            stop_reason="stop",
        )
        # Neither present AND not truncated → NOT_FIXED (not AMBIGUOUS).
        assert result["status"] == VerifyStatus.NOT_FIXED
        assert result["truncated"] is False


class TestClassifyDefectMixed:
    def test_both_present(self):
        # Rare but possible — e.g., "The answer is 1914, not 1917."
        result = classify_defect(
            "The answer is 1914, not 1917.",
            expected="1914",
            wrong="1917",
        )
        assert result["status"] == VerifyStatus.MIXED
        assert result["has_expected"] is True
        assert result["has_wrong"] is True


class TestClassifyDefectRegression:
    """Regression-check semantics: only presence-of-expected matters."""

    def test_regression_ok_with_empty_wrong(self):
        result = classify_defect(
            "The capital of Australia is **Canberra**.",
            expected="Canberra",
            wrong="",
        )
        assert result["has_expected"] is True
        assert result["status"] == VerifyStatus.FIXED

    def test_regression_truncated_is_ambiguous(self):
        # Truncated regression probe — can't conclude.
        result = classify_defect(
            "The capital of Australia is **Canb",
            expected="Canberra",
            wrong="",
        )
        assert result["truncated"] is True
        assert result["status"] == VerifyStatus.AMBIGUOUS
