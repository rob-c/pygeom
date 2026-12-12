"""GDML's whole vocabulary: expressions, isotopes, every solid, joins, matrices and surfaces.

``every.gdml`` has one of each, and its numbers were checked with a program that is not this one.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from pygeom import gdml
from pygeom.gdmlvalues import Values

EVERY = Path(__file__).parent / "every.gdml"


def _changed(tmp_path: Path, old: str, new: str) -> Path:
    """The file with one thing in it changed."""
    text = EVERY.read_text()
    assert old in text
    path = tmp_path / "changed.gdml"
    path.write_text(text.replace(old, new, 1))
    return path


# -- numbers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "value"), [
    ("7", 7.0), (" 2*(3 + 4) - 1 ", 13.0), ("-2^2", -4.0), ("+3/2", 1.5), ("2*cm + 5*mm", 2.5),
    ("pi*rad", 180.0), ("sqrt(16) + max(1, 2)", 6.0), ("3*MeV", 0.003),
])  # fmt: skip
def test_a_number_may_be_an_expression_of_units_and_functions(text: str, value: float) -> None:
    assert Values().number(text) == pytest.approx(value, rel=1e-15)


@pytest.mark.parametrize(("text", "refused"), [
    ("2 +", "no expression GDML can evaluate"), ("1/0", "no expression GDML can evaluate"),
    ("sqrt(-1)", "no expression GDML can evaluate"), ("(-1)^0.5", "no expression GDML"),
    ("width*2", "uses 'width' as a number, which it has not defined"),
    ("__import__('os')", "not an expression of numbers"), ("'2'", "not an expression of numbers"),
    ("~2", "not an expression of numbers"), ("inf", "no size or place"),
])  # fmt: skip
def test_what_is_no_number_is_refused_and_never_run(text: str, refused: str) -> None:
    with pytest.raises(gdml.GdmlError, match=refused):
        Values().number(text)


def test_names_are_worth_what_the_file_says_they_are() -> None:
    geometry = gdml.read(EVERY)
    assert geometry.constants == {"HALF": 0.5, "three": 3.0, "ONE": 7.5}
    assert geometry.solids["bx"].params == pytest.approx((0.2, 3.0, 4.0))
    index = geometry.matrices["RINDEX"]
    assert (index.columns, len(index.values), index.values[1]) == (2, 6, 1.33)
    assert index.values[0] == pytest.approx(2e-9)


def test_a_quantity_with_no_unit_and_an_unknown_definition_are_taken_as_they_are(
    tmp_path: Path,
) -> None:
    path = _changed(tmp_path, '<quantity name="len" type="length" value="20" unit="mm"/>',
                    '<quantity name="len" value="2"/><expression name="odd"/>')  # fmt: skip
    assert gdml.read(path).solids["bx"].params[0] == pytest.approx(0.2)


# -- tables ------------------------------------------------------------------------------------


def test_isotopes_composites_and_properties_are_read() -> None:
    geometry = gdml.read(EVERY)
    assert geometry.isotopes["U235"] == gdml.Isotope("U235", 92, 235, 235.01)
    assert geometry.elements["enrU"].isotopes == (("U235", 0.9), ("U238", 0.1))
    water, aluminium = geometry.materials["Water"], geometry.materials["Alu0xabc"]
    assert water.composite and water.parts == (("Hyd0x12", 2.0), ("Oxy", 1.0))
    assert water.properties == (("RINDEX", "RINDEX"), ("YIELD", "ONE"))
    assert (aluminium.z, aluminium.a, aluminium.parts) == (13.0, 26.98, ())


def test_a_solids_numbers_are_the_whole_lengths_the_file_states() -> None:
    solids = gdml.read(EVERY).solids
    assert solids["tr"].params == (2.0, 4.0, 6.0, 8.0, 10.0)
    assert solids["ct"].params == (1.0, 2.0, 6.0, 10.0, 80.0, 0.0, -0.6, -0.8, 0.0, 0.6, 0.8)
    assert solids["ph"].params == (0.0, 360.0, 6.0)
    assert solids["pc"].rows == ((-3.0, 1.0, 2.0), (4.0, 1.0, 5.0))
    assert solids["xt"].rows[0] == (-1.0, -1.0) and solids["xt"].rows[5] == (3.0, 0.5, 0.2, 1.5)


def test_the_direction_a_tube_is_cut_in_has_no_unit(tmp_path: Path) -> None:
    path = _changed(tmp_path, 'highZ="0.8" lunit="cm"', 'highZ="0.8" lunit="mm"')
    assert gdml.read(path).solids["ct"].params[:3] == pytest.approx((0.1, 0.2, 0.6))
    assert gdml.read(path).solids["ct"].params[5:] == (0.0, -0.6, -0.8, 0.0, 0.6, 0.8)


def test_a_join_has_the_place_and_the_turn_of_both_its_solids() -> None:
    union = gdml.read(EVERY).solids["un"]
    assert (union.shape, union.operands) == ("union", ("su", "or"))
    assert union.first == (4.0, 5.0, 6.0, 15.0, 0.0, 0.0)
    assert union.params == (1.0, 2.0, 3.0, 30.0, 40.0, 50.0)


def test_surfaces_assemblies_and_copies_are_read(tmp_path: Path) -> None:
    geometry = gdml.read(EVERY)
    assert geometry.surfaces["os1"].properties == (("RINDEX", "RINDEX"),)
    assert geometry.skins == [gdml.SkinSurface("skin", "os1", "vun")]
    assert geometry.borders == [gdml.BorderSurface("bord", "os2", "pp", "pq")]
    assert geometry.volumes["asm"].solid == ""
    assert geometry.volumes["top"].placements[1].copy == 7
    scaled = _changed(tmp_path, '<physvol name="pq">', '<physvol name="pq"><scaleref ref="s1"/>')
    assert gdml.read(scaled).volumes["top"].placements[2].scale == (1.0, 1.0, -1.0)


def test_how_many_numbers_had_no_unit_is_counted(tmp_path: Path) -> None:
    assert gdml.read(EVERY).unitless == 0
    assert gdml.read(_changed(tmp_path, ' z="200" lunit="cm"', ' z="200"')).unitless == 1


def test_a_volumes_auxiliaries_are_kept_with_their_units(tmp_path: Path) -> None:
    said = ('<auxiliary auxtype="limit" auxvalue="2" auxunit="mm"/>'
            '<auxiliary auxtype="sensitive" auxvalue="yes"/>')  # fmt: skip
    geometry = gdml.read(_changed(tmp_path, '<solidref ref="un"/>', f'<solidref ref="un"/>{said}'))
    assert geometry.volumes["vun"].auxiliary == {"limit": "2*mm", "sensitive": "yes"}
    assert said.replace("><", ">\n      <") in gdml.text(geometry)


@pytest.mark.parametrize(("old", "new", "refused"), [
    ('<property name="YIELD" ref="ONE"/>', '<property name="YIELD" ref="NONE"/>',
     "property 'YIELD' of 'Water' refers to 'NONE'"),
    ('value="1" unit="g/cm3"', 'value="1" unit="lb/ft3"', "unknown unit 'lb/ft3'"),
    ('<physvolref ref="pp"/>', "", "names 1 placed volumes and not the two"),
    ('surfaceproperty="os1"', 'surfaceproperty="os9"', "optical surface 'os9'"),
    ('<solidref ref="un"/>', '<solidref ref="un"/><divisionvol/>', "divided by a <divisionvol>"),
])  # fmt: skip
def test_what_a_file_refers_to_and_lacks_is_refused_by_name(
    tmp_path: Path, old: str, new: str, refused: str
) -> None:
    with pytest.raises(gdml.GdmlError, match=refused):
        gdml.read(_changed(tmp_path, old, new))


# -- written back --------------------------------------------------------------------------------


def test_everything_written_is_read_back_the_same(tmp_path: Path) -> None:
    """To the last digit, but for a matrix's text, which is its own words and not its numbers."""
    first = gdml.read(EVERY)
    gdml.write(tmp_path / "one.gdml", first)
    back = gdml.read(tmp_path / "one.gdml")
    for table in ("isotopes", "elements", "materials", "solids", "surfaces", "skins", "borders"):
        assert getattr(back, table) == getattr(first, table), table
    assert back.constants == first.constants and back.unitless == 0
    assert back.matrices["RINDEX"].values == first.matrices["RINDEX"].values
    for name, volume in first.volumes.items():
        places = [replace(place, name="") for place in volume.placements]
        assert [replace(place, name="") for place in back.volumes[name].placements] == places


def test_a_placement_turned_and_mirrored_is_written_with_both() -> None:
    geometry = gdml.read(EVERY)
    place = replace(geometry.volumes["top"].placements[1], name="", scale=(1.0, 1.0, -1.0))
    geometry.volumes["top"].placements[1:] = [place]
    written = gdml.text(geometry, digits=3)
    assert '<scale name="vbx0x99_1intopscl" x="1" y="1" z="-1"/>' in written
    assert '<rotationref ref="vbx0x99_1intoprot"/>' in written


def test_what_nothing_is_made_of_is_written_last_and_nucleons_when_they_are_said() -> None:
    geometry = gdml.read(EVERY)
    geometry.materials.clear()
    geometry.elements = {"O": gdml.Element("O", "O", 8, 15.999, n=16)}
    written = gdml.text(geometry)
    assert '<element name="O" formula="O" Z="8" N="16">' in written
    assert written.index("<element") < written.index('<isotope name="U235" N="235" Z="92">')


def test_an_isotope_two_elements_are_made_of_is_written_once() -> None:
    geometry = gdml.read(EVERY)
    geometry.elements["depU"] = replace(geometry.elements["enrU"], name="depU")
    assert gdml.text(geometry).count('<isotope name="U235"') == 1


def test_a_volume_placed_but_never_defined_is_still_named_where_it_is_placed() -> None:
    geometry = gdml.read(EVERY)
    geometry.volumes["asm"].placements.append(gdml.Placement("ghost"))
    assert '<volumeref ref="ghost"/>' in gdml.text(geometry)


def test_what_a_section_may_hold_besides_is_passed_over(tmp_path: Path) -> None:
    text = EVERY.read_text().replace("<materials>", "<materials><notes/>", 1)
    (tmp_path / "noted.gdml").write_text(text.replace("<structure>", "<structure><notes/>", 1))
    assert gdml.read(tmp_path / "noted.gdml").volumes == gdml.read(EVERY).volumes


def test_a_solid_gdml_has_no_element_for_is_refused_by_name() -> None:
    geometry = gdml.read(EVERY)
    geometry.solids["egg"] = gdml.Solid("egg", "egg", (1.0,))
    with pytest.raises(gdml.GdmlError, match="'egg' is a 'egg', which this writer"):
        gdml.text(geometry)


def test_a_matrix_keeps_the_lines_its_numbers_were_written_on(tmp_path: Path) -> None:
    path = _changed(tmp_path, 'coldim="2" values="2.0*eV 1.33 3.0*eV', 'coldim="2"\n'
                              ' values="2.0*eV 1.33\n  3.0*eV')  # fmt: skip
    matrix = gdml.read(path).matrices["RINDEX"]
    assert matrix.text == "2.0*eV 1.33\n  3.0*eV 1.35 4.0*eV 1.40"
    assert matrix.values[2:4] == (pytest.approx(3e-9), 1.35)
