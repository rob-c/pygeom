"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing layer.

The host file, `tests/test_geom_gdml.py`, also exercises the adapters around this
engine - the pad painter, the plotly and pyvista backends, the class layer.
"""

from pathlib import Path

import pytest

from pygeom import gdml

DOCUMENT = """<?xml version="1.0"?>
<gdml xmlns:gdml="http://cern.ch/2001/Schemas/GDML">
 <define>
  <position name="posUp" unit="cm" x="0" y="0" z="10"/>
  <rotation name="rX" unit="deg" x="90" y="0" z="0"/>
  <constant name="notAPlacement" value="1"/>
 </define>
 <materials>
  <element name="argon" formula="Ar" Z="18"><atom value="39.948"/></element>
  <material name="LAr" formula="LAr">
   <D value="1.396" unit="g/cm3"/>
   <fraction n="1.0" ref="argon"/>
  </material>
  <material name="Mixture" formula="Mixture">
   <D value="2.0" unit="g/cm3"/>
   <composite n="0.5" ref="LAr"/>
  </material>
 </materials>
 <solids>
  <box name="box1" lunit="cm" x="2" y="4" z="6"/>
  <tube name="tube1" lunit="cm" rmax="5" z="3"/>
  <tube name="tube2" lunit="mm" rmin="1" rmax="5" z="3" startphi="10" deltaphi="90"/>
  <subtraction name="cut">
   <first ref="box1"/>
   <second ref="tube1"/>
   <positionref ref="posUp"/>
   <rotationref ref="rX"/>
  </subtraction>
 </solids>
 <structure>
  <volume name="world">
   <solidref ref="box1"/>
   <materialref ref="LAr"/>
   <physvol>
    <volumeref ref="inner"/>
    <positionref ref="posUp"/>
    <rotationref ref="rX"/>
   </physvol>
   <physvol>
    <volumeref ref="inner"/>
    <position unit="m" x="1" y="2" z="3"/>
    <rotation unit="deg" x="0" y="0" z="45"/>
   </physvol>
   <physvol><volumeref ref="inner"/></physvol>
  </volume>
  <volume name="inner">
   <solidref ref="cut"/>
   <materialref ref="LAr"/>
  </volume>
 </structure>
 <setup name="Default"><world ref="world"/></setup>
</gdml>
"""

def written(tmp_path: Path, text: str = DOCUMENT, name: str = "geometry.gdml") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def matter_in_define(text: str) -> str:
    """The document with what it says matter is made of stated in ``<define>`` instead.

    ROOT's reader dispatches on each element's own name rather than on the section it sits in,
    so both spellings are one file to it.
    """
    opening, closing = "<materials>", "</materials>"
    start, end = text.index(opening) + len(opening), text.index(closing)
    matter = text[start:end]
    emptied = text[:start - len(opening)] + "<materials/>" + text[end + len(closing):]
    return emptied.replace("</define>", matter + " </define>")


def matter_under_gdml(text: str) -> str:
    """The document with what it says matter is made of stated as children of ``<gdml>`` itself.

    This is what Geant4's exporter writes: its isotopes, elements and materials sit between an
    empty ``<define>`` and an empty ``<materials/>``, and ROOT's reader reads them there.
    """
    opening, closing = "<materials>", "</materials>"
    start, end = text.index(opening) + len(opening), text.index(closing)
    matter = text[start:end]
    emptied = text[:start - len(opening)] + "<materials/>" + text[end + len(closing):]
    return emptied.replace("</define>", "</define>" + matter)

def test_every_table_of_the_file_is_read(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path))
    assert geometry.elements["argon"] == gdml.Element("argon", "Ar", 18, 39.948)
    assert geometry.materials["LAr"] == gdml.Material("LAr", 1.396, (("argon", 1.0),))
    assert geometry.materials["Mixture"].parts == (("LAr", 0.5),)
    assert geometry.positions["posUp"] == (0.0, 0.0, 10.0)
    assert geometry.rotations["rX"] == (90.0, 0.0, 0.0)
    assert geometry.world == "world"

def test_a_solid_is_read_in_the_unit_the_file_states(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path))
    assert geometry.solids["box1"].params == (2.0, 4.0, 6.0)
    assert geometry.solids["tube2"].params == pytest.approx((0.1, 0.5, 0.3, 10.0, 90.0))

def test_a_tube_with_no_inner_radius_is_solid_and_goes_right_round(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path))
    assert geometry.solids["tube1"].params == (0.0, 5.0, 3.0, 0.0, 360.0)

def test_a_subtraction_names_its_operands_and_the_second_ones_place(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path))
    assert geometry.solids["cut"].operands == ("box1", "tube1")
    assert geometry.solids["cut"].params == (0.0, 0.0, 10.0, 90.0, 0.0, 0.0)

def test_a_placement_is_named_or_stated_in_place(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path))
    placed = geometry.volumes["world"].placements
    assert placed[0] == gdml.Placement("inner", (0.0, 0.0, 10.0), (90.0, 0.0, 0.0))
    assert placed[1] == gdml.Placement("inner", (100.0, 200.0, 300.0), (0.0, 0.0, 45.0))
    assert placed[2] == gdml.Placement("inner")

def test_the_counts_are_the_nodes_of_the_tree_level_by_level(tmp_path: Path) -> None:
    counts = gdml.read(written(tmp_path)).counts()
    assert (counts.nodes, counts.volumes, counts.max_level) == (4, 2, 1)
    assert counts.levels == (1, 3)

def test_a_file_without_a_setup_names_no_world_volume(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<setup name="Default"><world ref="world"/></setup>', "")
    with pytest.raises(gdml.GdmlError, match="has no <setup>"):
        gdml.read(written(tmp_path, text))

def test_a_setup_naming_a_volume_the_file_lacks_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<world ref="world"/>', '<world ref="nowhere"/>')
    with pytest.raises(gdml.GdmlError, match="names the volume 'nowhere'"):
        gdml.read(written(tmp_path, text)).counts()

def test_a_physvol_placing_a_volume_the_file_lacks_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<volumeref ref="inner"/>', '<volumeref ref="ghost"/>', 1)
    with pytest.raises(gdml.GdmlError, match="places the volume 'ghost'"):
        gdml.read(written(tmp_path, text)).counts()

def test_a_physvol_with_no_volumeref_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace("<physvol><volumeref ref=\"inner\"/></physvol>", "<physvol/>")
    with pytest.raises(gdml.GdmlError, match="has no <volumeref>"):
        gdml.read(written(tmp_path, text))

def test_a_placement_naming_a_table_entry_the_file_lacks_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<positionref ref="posUp"/>', '<positionref ref="posDown"/>')
    with pytest.raises(gdml.GdmlError, match="names the position 'posDown'"):
        gdml.read(written(tmp_path, text))

def test_a_solid_with_no_attribute_for_a_parameter_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<box name="box1" lunit="cm" x="2" y="4" z="6"/>',
                            '<box name="box1" lunit="cm" y="4" z="6"/>')
    with pytest.raises(gdml.GdmlError, match="<box> has no 'x' attribute"):
        gdml.read(written(tmp_path, text))

def test_a_unit_the_reader_does_not_know_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('unit="cm" x="0" y="0" z="10"', 'unit="furlong" x="0" y="0" z="10"')
    with pytest.raises(gdml.GdmlError, match="unknown unit 'furlong'"):
        gdml.read(written(tmp_path, text))

def test_a_material_stating_no_density_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<D value="1.396" unit="g/cm3"/>', "")
    with pytest.raises(gdml.GdmlError, match="states no <D> density"):
        gdml.read(written(tmp_path, text))

def test_a_subtraction_with_no_second_operand_is_refused(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<second ref="tube1"/>', "")
    with pytest.raises(gdml.GdmlError, match="states no <second ref="):
        gdml.read(written(tmp_path, text))

def test_a_section_the_reader_does_not_know_is_left_alone(tmp_path: Path) -> None:
    text = DOCUMENT.replace("<structure>", "<extension><x/></extension>\n<structure>")
    assert gdml.read(written(tmp_path, text)).world == "world"

def test_a_shape_the_reader_does_not_know_carries_no_parameters(tmp_path: Path) -> None:
    text = DOCUMENT.replace('<box name="box1" lunit="cm" x="2" y="4" z="6"/>',
                            '<box name="box1" lunit="cm" x="2" y="4" z="6"/>\n'
                            '  <trapezoid name="odd" lunit="cm" z="1"/>')
    assert gdml.read(written(tmp_path, text)).solids["odd"].params == ()


def test_matter_in_define_is_read_as_though_it_sat_in_materials(tmp_path: Path) -> None:
    geometry = gdml.read(written(tmp_path, matter_in_define(DOCUMENT)))
    assert geometry.elements["argon"] == gdml.Element("argon", "Ar", 18, 39.948)
    assert geometry.materials["LAr"] == gdml.Material("LAr", 1.396, (("argon", 1.0),))
    assert geometry.materials["Mixture"].parts == (("LAr", 0.5),)
    assert geometry.world == "world"


def test_an_isotope_in_define_is_read_before_the_element_that_counts_it(tmp_path: Path) -> None:
    isotope = '<isotope N="40" Z="18" name="ar40"><atom value="39.9624"/></isotope>\n  '
    element = '<element name="argon" formula="Ar" Z="18"><fraction n="1.0" ref="ar40"/></element>'
    text = matter_in_define(DOCUMENT.replace(
        '<element name="argon" formula="Ar" Z="18"><atom value="39.948"/></element>',
        isotope + element))  # fmt: skip
    geometry = gdml.read(written(tmp_path, text))
    assert geometry.isotopes["ar40"] == gdml.Isotope("ar40", 18, 40, 39.9624)
    assert geometry.elements["argon"].isotopes == (("ar40", 1.0),)



def test_matter_stated_under_gdml_itself_is_read_too(tmp_path: Path) -> None:
    """The shape Geant4's exporter writes, down to the empty sections either side of it."""
    geometry = gdml.read(written(tmp_path, matter_under_gdml(DOCUMENT)))
    assert geometry.elements["argon"] == gdml.Element("argon", "Ar", 18, 39.948)
    assert geometry.materials["LAr"] == gdml.Material("LAr", 1.396, (("argon", 1.0),))
    assert geometry.materials["Mixture"].parts == (("LAr", 0.5),)
    assert geometry.volumes["world"].material == "LAr"
    assert geometry.world == "world"
