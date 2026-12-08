# Gases, ions and substrates in plasma-surface interactions

Reference notes for choosing what to simulate with this package: the feed gases and
substrates that matter in plasma processing (etching, deposition, sputtering, ashing,
cleaning), the ions each gas forms, typical ion energies, and the source of each
statement.

Page numbers are the printed page numbers of each book or journal; slide numbers refer
to the course notes.

Each statement carries a source key from the table below. **(GK)** marks general
knowledge that the sources listed here do not state; check it against the reference data
before citing it.

## Sources

| Key | Reference | What it supports here |
|---|---|---|
| C | J. W. Coburn, *Plasma Etching and Reactive Ion Etching: The Fundamentals and Applications*, short course notes, Sections 1 to 8 | Ions in Ar, O2 and CF4 plasmas; CF4 ion mass spectra; gases and products for each material; ion energies and fluxes |
| WC | H. F. Winters and J. W. Coburn, "Surface science aspects of etching reactions," *Surf. Sci. Rep.* **14**, 161–269 (1992) | Beam studies of Si, SiO2 and metals with F, XeF2, Cl2, CFx and Ar+; etch yields; neutral-to-ion flux ratios |
| HG | D. W. Hess and D. B. Graves, "Plasma-enhanced etching and deposition," in *Microelectronics Processing: Chemical Engineering Aspects*, Adv. Chem. Ser. **221**, pp. 377–440 (American Chemical Society, 1989) | PECVD (a-Si:H, SiNx, SiO2, conducting films, carbon); etch chemistries; ion energies in reactors |
| CC | F. F. Chen and J. P. Chang, *Lecture Notes on Principles of Plasma Processing* (Kluwer Academic/Plenum, 2003) | Cl2 and O2 reaction sets with thresholds; CF4 reaction scheme; ion-enhanced etching of Si by Cl+ and Cl; PECVD of SiO2 and ZrO2 |
| LL | M. A. Lieberman and A. J. Lichtenberg, *Principles of Plasma Discharges and Materials Processing*, 2nd ed. (Wiley, 2005) | Rate coefficients for Ar, O2 and Cl2 discharges |
| CO | L. G. Christophorou and J. K. Olthoff, *Fundamental Electron Interactions with Plasma Processing Gases* (Springer, 2004), doi:10.1007/978-1-4419-8971-0 | Electron-impact ionization, dissociation and attachment of the fluorocarbon and chlorine-containing gases below (updates the reviews that follow) |
| CO-CF4 | L. G. Christophorou, J. K. Olthoff and M. V. V. S. Rao, "Electron interactions with CF4," *J. Phys. Chem. Ref. Data* **25**, 1341 (1996), doi:10.1063/1.555986 | CF4 |
| CO-CHF3 | L. G. Christophorou, J. K. Olthoff and M. V. V. S. Rao, "Electron interactions with CHF3," *J. Phys. Chem. Ref. Data* **26** (1997) | CHF3 |
| CO-Cl2 | L. G. Christophorou and J. K. Olthoff, "Electron interactions with Cl2," *J. Phys. Chem. Ref. Data* **28**, 131 (1999), doi:10.1063/1.556036 | Cl2 |
| CO-SF6 | L. G. Christophorou and J. K. Olthoff, "Electron interactions with SF6," *J. Phys. Chem. Ref. Data* **29**, 267 (2000), doi:10.1063/1.1288407 | SF6 |
| CO-C4F8 | L. G. Christophorou and J. K. Olthoff, "Electron interactions with c-C4F8," *J. Phys. Chem. Ref. Data* **30**, 449 (2001) | c-C4F8 |
| CO-BCl3 | L. G. Christophorou and J. K. Olthoff, "Electron interactions with BCl3," *J. Phys. Chem. Ref. Data* **31**(4) (2002) | BCl3 |
| IT-O2 | Y. Itikawa, "Cross sections for electron collisions with oxygen molecules," *J. Phys. Chem. Ref. Data* **38**, 1 (2009), doi:10.1063/1.3025886 | O2 |
| SO-CH4 | M.-Y. Song *et al.*, "Cross sections for electron collisions with methane," *J. Phys. Chem. Ref. Data* **44**, 023101 (2015), doi:10.1063/1.4918630 | CH4 |
| CH-SiH4 | H. Chatham, D. Hils, R. Robertson and A. Gallagher, "Total and partial electron collisional ionization cross sections for CH4, C2H6, SiH4, and Si2H6," *J. Chem. Phys.* **81**, 1770 (1984), doi:10.1063/1.447848 | SiH4 (partial ionization) |
| SO-NF3 | M.-Y. Song *et al.*, "Cross sections for electron collisions with NF3," arXiv:1801.01691 | NF3 |
| LX | LXCat, open-access database of electron and ion scattering cross sections, https://lxcat.net | Cross-section sets for most gases below |

Still to find: reference data for HBr, NH3, N2O, H2 and N2 (look in LXCat and the
*J. Phys. Chem. Ref. Data* series).

**What electron-impact data tell you.** The reviews above give the ions made when one
electron hits the parent molecule. The ions that reach a surface in a real plasma also
come from ionizing radicals (CF3 ionizes at 9.6 eV, CF4 at 15.6 eV [C]) and from charge
exchange, so the ion mix depends on plasma density. A claim about the dominant ion should
name the regime, for example "CF3+ dominates in low-density CF4 plasmas" [C].

## Gases and the ions they form

### Inert gases

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| Ar | Sputter deposition (magnetron sputtering, "probably the largest dry processing business"); the standard ion in ion-assisted etching studies; dilution; actinometry | Ar+ dominant; Ar++ rare | Metastable Ar | C (Sec. 1 slide 38; Sec. 3 slides 44, 68), WC, CC |
| He, Ne, Kr, Xe | He: wafer backside cooling, very low sputter yield. Ne, Xe: beam studies, sputtering | He+, Ne+, Kr+, Xe+. Xe added to CF4 gives a large Xe+ fraction (ionization potential 12 eV) | | C (Sec. 1 slides 35–37), WC |

### Oxygen-containing gases

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| O2 | Resist ashing and stripping (the first and most common plasma application); resist trimming; additive to CF4 and Cl2; wall cleaning; oxidizer in PECVD | O2+ and O+ dominant. O2 to O2+ threshold 12.2 eV. O- from dissociative attachment (3.6 eV); negative ions do not reach surfaces | O (dissociation threshold 6 eV), O3, O2(a1Δg) | C (Sec. 1 slide 38; Sec. 2 slide 12), CC (Table 2, p. 144), IT-O2, LL |
| N2O, CO, CO2, H2O | Oxidizers for PECVD SiO2 with SiH4. H2O: ashing and treatment against corrosion after Al etching | (GK) N2O+, NO+, O+; H2O+, H3O+ | O, OH | HG (p. 430), C (Sec. 6 slides 10–11) |

### Fluorine-containing gases

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| CF4 | Etching Si, poly-Si, SiO2, Si3N4; the worked example in every source | CF3+ dominates in low-density plasmas; CF+, CF2+, C+, F+ can dominate in high-density plasmas. No CF4+ parent ion: CF4 ionizes only dissociatively. Measured ion spectra: CF3+ far above COF2+, COF+, CF+, CHF2+, C2F5+, SiF3+ | F, CF3, CF2, CF | C (Sec. 1 slide 38; Sec. 5 slides 81–84; Sec. 7 slides 30–32), CC (Fig. 31, p. 179), CO-CF4 |
| C2F6, c-C4F8, CHF3, CH2F2, CH3F | Fluorine-poor, polymer-forming gases for SiO2 and Si3N4 contact etching, heavily diluted in Ar; CH2F2 and CH3F for Si3N4 selectivity; c-C4F8 is the deposition step of the Bosch process | C2F6: fragment ions only, no parent. CHF2+ observed. (GK) c-C4F8 gives CF+, CF2+, CF3+, C2F4+, C3F5+ | CFx; fluorocarbon film on surfaces | C (Sec. 1 slide 27; Sec. 5 slides 14, 21, 24), CC, CO-C4F8, CO-CHF3 |
| SF6, NF3 | Si etching (isotropic, cryogenic, Bosch etch step); W etchback; chamber cleaning (SF6/O2) | (GK) SF5+ dominant, then SF3+; NF2+, NF+. SF6- from attachment | F | C (Sec. 1 slide 28; Sec. 4 slide 27; Sec. 6 slide 27), CC (p. 206), CO-SF6, SO-NF3 |
| XeF2, F2 | Beam studies: XeF2 with Ar+ on Si is the model system for ion-assisted etching | XeF2+ and XeF+ seen in mass spectra | F | WC, HG (p. 388) |

### Chlorine- and bromine-containing gases

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| Cl2 | Poly-Si gate etching; Al (with BCl3); III-V (Cl2/Ar); HfO2, ZrO2; Ti; Cr (with O2); Cu above 200 °C | Cl2+ and Cl+. Thresholds: Cl2 to Cl2+ 11.5 eV, Cl to Cl+ 13.0 eV. Charge transfer Cl+ + Cl2 gives Cl2+ + Cl. Cl- from attachment | Cl (dissociation threshold 2.5 eV) | C (Sec. 1 slide 27; Sec. 4 slide 32), CC (Table 3, pp. 147, 156), CO-Cl2, LL |
| HBr (Br2) | The most common Br source; Cl2/HBr is the standard Si gate etch when profile control matters; HBr/O2 resist trimming; In-containing III-V | (GK) HBr+, Br+, H+ | Br, H | C (Sec. 5 slide 19; Sec. 6 slides 21–22, 33) |
| BCl3 | With Cl2, "the most commonly used" Al etch mixture; removes native Al2O3 and scavenges O; HfO2 | (GK) BCl2+ dominant, then BCl3+, BCl+, Cl+ | BClx (x < 3), the species that reduce Al2O3 | C (Sec. 6 slides 3–5, 24), HG (p. 418), CO-BCl3 |
| CCl4, CHCl3, SiCl4, HCl, CF3Cl | Sources of carbon or Si for sidewall passivation in Al and III-V etching. CF3Cl behaves like Cl2 because attachment ejects Cl- | CCl4- from attachment | CClx, SiCl2 | C (Sec. 1 slide 28; Sec. 4 slides 21–22; Sec. 6 slides 13, 31) |

### Hydrogen, nitrogen and carbon

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| H2 | Removes F as HF, making fluorocarbon chemistry polymer-forming (SiO2/Si selectivity); H atoms etch Si to SiH4 | H+, H2+, H3+ | H | C (Sec. 1 slide 57; Sec. 5 slide 41), HG (pp. 410–417), WC |
| N2, NH3, N2/H2 | SiNx PECVD with SiH4; resist stripping on low-k films; additive (N2 forms FCN and improves Al/resist selectivity) | (GK) N2+, N+; NH3+, NH2+, NH4+ | N, NHx, FCN | HG (pp. 428–429), C (Sec. 5 slide 27; Sec. 6 slide 9) |
| CH4 (and other hydrocarbons) | Diamond-like carbon and diamond (CH4/H2); III-V and II-VI etching to metal alkyls | CHx+ (x = 0 to 5), H+, H2+, C2Hx+. (GK) CH5+ and C2H5+ dominate at higher pressure | H, CHx, C2Hx | C (Sec. 1 slide 57; Sec. 6 slides 34–38), HG (pp. 431–432), SO-CH4 |

### Deposition precursors

| Gas | Main uses | Ions | Radicals | Sources |
|---|---|---|---|---|
| SiH4 | a-Si:H, "the most widely studied PECVD film"; SiNx (with NH3 or N2); SiO2 (with N2O) | "H, SiH, SiH2, SiH3, and their positive ions," no branching given. (GK) SiH2+, SiH3+ | SiH3, SiH2, H | HG (pp. 425–430), CH-SiH4 |
| TEOS (Si(OC2H5)4) with O2 | Conformal PECVD SiO2 | Not given | TEOS fragments, O | CC (pp. 101, 169) |
| SiH2Cl2, WF6, MoF6, TiCl4, TaCl5, Zr(OC4H9)4 | Poly-Si, W, Mo, TiN, silicide and ZrO2 films | Zr(OC4H9)4 with O2: Zr+, ZrO+, ZrO2H+ measured | | HG (p. 431, Table V), CC (pp. 165–166) |
| B2H6, PH3 | Doping; B+, P+ and As+ for implantation | | | HG (pp. 427, 430), CC (p. 100) |

**Most important gases**, by the space all the sources give them: Ar, O2, CF4 and the other
fluorocarbons, Cl2, HBr, BCl3, SF6 and H2; for deposition, SiH4, NH3 and CH4.

## Substrates

Materials Project IDs are given where the bulk crystal is there; every crystalline
material in this table can be found by formula at https://next-gen.materialsproject.org.
"No" means the material is amorphous, disordered or organic and has to be built (melt
and quench for amorphous films, special quasirandom structures for random alloys, a
polymer builder for resists).

| Material | Processes and gases | Products and notes | Materials Project | Sources |
|---|---|---|---|---|
| Si, poly-Si | The model system for every chemistry: F etches it spontaneously; Cl and Br need ion bombardment; H forms SiH4 | SiF4 (also Si2F6, SiF2), SiCl4 and SiCl2, SiBr4, SiH4. Fluorinated layer 10–20 Å thick | mp-149 | WC, HG, CC, C |
| SiO2 | Fluorocarbon etching (oxygen in the oxide removes the carbon film, hence the selectivity over Si); PECVD from SiH4/N2O or TEOS/O2; gate oxide, hard mask | SiF4, CO, CO2, COF2. Etching by Cl or Br is endothermic | Crystalline polymorphs (quartz, cristobalite); device oxides are amorphous, so no | WC, HG, CC, C |
| Si3N4, SiNx | Fluorocarbon etching (CH2F2, CH3F for nitride selectivity); PECVD from SiH4/NH3, 15–30 at.% H | SiF4, N2, FCN | α- and β-Si3N4; PECVD SiNx:H no | HG (pp. 428–430), C (Sec. 5) |
| a-Si:H | The most studied PECVD film, 5–35 at.% H | | No | HG (pp. 425–427) |
| Photoresist, organics | O2 ashing, trimming, N2/H2 stripping; supplies carbon to sidewalls | CO, CO2, H2O, HF | No | C (Sec. 6 slides 14–22), HG (pp. 420–422) |
| Carbon films | Diamond-like carbon, diamond (CH4/H2); fluorocarbon films deposited during oxide etching | | Diamond mp-66, graphite mp-48; amorphous films no | HG (pp. 431–432), C (Sec. 1 slide 57), WC |
| Low-k SiCOH | Etched like SiO2; damaged by O2 stripping, so N2/H2 or NH3 instead | | No | C (Sec. 5 slide 27), CC (pp. 202–204) |
| High-k HfO2, ZrO2 | BCl3/Cl2 or Cl2 etching; ZrO2 PECVD | HfCl4, ZrClx | HfO2 (monoclinic) mp-352; ZrO2 yes | C (Sec. 6 slide 24), CC (pp. 160–166) |
| SiC | F chemistry with O2 | SiF4, CO | Yes (several polytypes) | C (Sec. 5 slide 28) |
| Al, Al-Cu | BCl3/Cl2 (sometimes with N2); native Al2O3 must be removed first; F cannot etch Al (AlF3 is involatile) | Al2Cl6, AlCl3 | Al mp-134; Al-Cu solid solution no (Al2Cu yes) | C (Sec. 6 slides 2–13), HG (pp. 418–419), WC |
| W, Mo, Ta, Ti, TiN, silicides | SF6 or NF3 (W etchback); Cl or Br when the profile matters; WF6 CVD; Ta sputter targets | WF6, TiCl4, oxyhalides such as WO2F2 and MoO2Cl2 | W mp-91; Mo, Ta, Ti, TiN, WSi2, TiSi2, MoSi2, CoSi2, NiSi yes | C (Sec. 1 slide 46; Sec. 6 slides 25–28), HG (p. 431), CC (p. 101) |
| Cu, Ni, Fe, Co, Pt, Au | No volatile halides at room temperature, so sputtering or damascene; Cu with Cl only above 200 °C | Cu3Cl3 | Cu mp-30; the others yes | C (Sec. 1 slide 47; Sec. 6 slide 40; Sec. 8 slide 46), CC (pp. 201–202) |
| GaAs, InP, AlGaAs, GaN; II-VI | Cl2/Ar, BCl3, HBr (for In), CH4/H2 | Ga2Cl6, InCl3 (needs about 200 °C), AsCl3 | GaAs mp-2534, GaN mp-804, InP yes; AlGaAs random alloy no | C (Sec. 6 slides 29–38), HG (pp. 416–417) |
| Al2O3, Y2O3, quartz, stainless steel (chamber walls) | Radical recombination on walls sets radical densities: the Cl recombination probability runs from about 0.05 to 0.85 depending on the wall and its temperature | Wall coatings; sputtered wall material in the plasma | Al2O3 mp-1143, Y2O3 and quartz yes; anodized Al and stainless steel no | C (Sec. 4 slides 37–44; Sec. 8 slide 42) |

**Most important substrates:** Si, SiO2, Si3N4, photoresist, Al and W, then a-Si:H,
carbon films, III-V compounds, TiN, Cu, low-k and high-k dielectrics.

## Ion energies, fluxes and incidence

- **Energies:** in high-density sources (inductive, ECR, helicon) the plasma potential is
  10–50 eV and the self-bias about 25 eV; capacitive RIE gives hundreds of eV, "from a few
  volts to more than 500 V" [C (Sec. 3 slides 11, 22, 33), CC (p. 193), HG (p. 381)].
  PECVD causes less damage than sputter deposition because its ion energies are lower
  [HG (p. 392)]. Beam studies use 0.5–5 keV [WC].
- **Molecular ions:** below about 1 keV each atom of a molecular ion acts as a separate
  projectile and the ion energy is shared by mass [C (Sec. 3 slide 44)]. A 100 eV CF3+
  gives about 17 eV to C and 28 eV to each F.
- **Neutral and ion fluxes:** the neutral-to-ion flux ratio in plasmas is about 50 to 500
  [WC (p. 171)]; the ion-to-neutral density fraction is about 1e-2 in high-density
  plasmas and as low as 1e-6 in low-density plasmas [C (Sec. 1 slide 38)].
- **Incidence:** sheath ions arrive within a few degrees of normal at the wafer. The yield
  of Cl+ with Cl on poly-Si is flat from 0 to 40° and falls at larger angles; physical
  sputtering peaks near 60° [CC (pp. 176–179)].
- **Thresholds and yields:** physical sputtering of poly-Si starts at about 35 eV for Ar+
  and about 10 eV for Cl+; the yield of Cl+ with Cl reaches about 4 Si per ion at 35–75 eV
  and scales as the square root of the energy [CC (pp. 172–176)]. With XeF2, 1 keV Ar+
  removes up to 25 Si per ion; with Cl2, 3.5–5.3 [WC (pp. 221–243)].

## Not covered by these sources

Modern high-aspect-ratio etch gases (C4F6), atomic layer etching and deposition cycles,
EUV resists, fusion surfaces (H, D and He on W), and biomedical plasmas.

## What this package simulates today

- **Ions:** any element as a single atom, and the molecules O2, Cl2, BCl, BCl2 and BCl3
  (`py/physics/projectiles.py`). Molecular ions from the tables above that are not there
  yet include CF3+, CF2+, CF+, SF5+, HBr+, H3+, N2+ and SiH3+.
- **Example substrates:** Si(100), W(100), diamond C(100), quartz SiO2(0001) and 2H-WS2
  (`py/structures/`).
