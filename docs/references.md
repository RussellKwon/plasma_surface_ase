# Gases, ions and substrates in plasma etching

Reference notes for choosing what to simulate with this package, which runs cumulative
ion and radical impacts on a surface: the feed gases and substrates that matter in
plasma etching (resist ashing and chamber cleaning included), the ions each gas forms,
typical ion energies, and the source of each statement.

Page numbers are the printed page numbers of each book or journal; slide numbers refer
to the course notes.

Each statement carries a source key from the table below. **(GK)** marks general
knowledge that the sources listed here do not state; check it against the reference data
before citing it.

## Sources

| Key | Reference | What it supports here |
|---|---|---|
| C | J. W. Coburn, *Plasma Etching and Reactive Ion Etching: The Fundamentals and Applications*, short course notes, Sections 1 to 8 | Ions in Ar, O2 and CF4 plasmas; CF4 ion mass spectra; gases and products for each material; ion energies and fluxes |
| WC | H. F. Winters and J. W. Coburn, "Surface science aspects of etching reactions," *Surf. Sci. Rep.* **14**, 161–269 (1992) | Beam studies of Si, SiO2 and metals with F, Cl2, CFx and Ar+; etch yields; neutral-to-ion flux ratios |
| HG | D. W. Hess and D. B. Graves, "Plasma-enhanced etching and deposition," in *Microelectronics Processing: Chemical Engineering Aspects*, Adv. Chem. Ser. **221**, pp. 377–440 (American Chemical Society, 1989) | Etch chemistries; ion energies in reactors |
| CC | F. F. Chen and J. P. Chang, *Lecture Notes on Principles of Plasma Processing* (Kluwer Academic/Plenum, 2003) | Cl2 and O2 reaction sets with thresholds; CF4 reaction scheme; ion-enhanced etching of Si by Cl+ and Cl |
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
| SO-NF3 | M.-Y. Song *et al.*, "Cross sections for electron collisions with NF3," arXiv:1801.01691 | NF3 |
| LX | LXCat, open-access database of electron and ion scattering cross sections, https://lxcat.net | Cross-section sets for most gases below |
| HM | A. A. Hossain, S. Murphy, D. S. Catherall, A. J. Ardizzi and A. J. Minnich, "Atomic layer etching of niobium nitride using sequential exposures of O2 and H2/SF6 plasmas," *J. Vac. Sci. Technol. A* **43**(4) (2025), arXiv:2502.17745 | NbN: devices, reactive ion etching and atomic layer etching |
| KH | A. I. Khan *et al.*, "Surface conduction and reduced electrical resistivity in ultrathin noncrystalline NbP semimetal," *Science* **387**, 62–67 (2025), doi:10.1126/science.adq7096 | NbP films as interconnects |
| LIU | Y. Liu *et al.*, "Layer-by-layer thinning of MoS2 by plasma," *ACS Nano* **7**, 4202–4209 (2013), doi:10.1021/nn400644t | MoS2 thinning by Ar+ |
| XI | S. Xiao *et al.*, "Atomic-layer soft plasma etching of MoS2," *Sci. Rep.* **6**, 19945 (2016), doi:10.1038/srep19945 | MoS2 etching in SF6/N2 plasma |
| ZHU | H. Zhu *et al.*, "Remote plasma oxidation and atomic layer etching of MoS2," *ACS Appl. Mater. Interfaces* **8**, 19119–19126 (2016), doi:10.1021/acsami.6b04719 | MoS2 in O2 plasma |
| KRG | J. Kwon, A. S. Rosen and D. B. Graves, "Fine-tuning a universal machine-learned interatomic potential for oxygen plasma interactions with WS2," arXiv:2606.21632 (2026) | WS2 in O2 plasma |

Still to find: reference data for HF, F2, HBr, NH3, H2 and N2 (look in LXCat and the
*J. Phys. Chem. Ref. Data* series).

**What electron-impact data tell you.** The reviews above give the ions made when one
electron hits the parent molecule. The ions that reach a surface in a real plasma also
come from ionizing radicals (CF3 ionizes at 9.6 eV, CF4 at 15.6 eV [C]) and from charge
exchange, so the ion mix depends on plasma density. A claim about the dominant ion should
name the regime, for example "CF3+ dominates in low-density CF4 plasmas" [C].

## Gases and the ions they form

### Inert gases

| Gas | Main uses | Ions | Sources |
|---|---|---|---|
| Ar | The standard ion in ion-assisted etching studies; physical sputtering; dilution; actinometry | Ar+ dominant; Ar++ rare | C (Sec. 1 slide 38; Sec. 3 slides 44, 68), WC, CC |
| He, Ne, Kr, Xe | He: wafer backside cooling, very low sputter yield. Ne, Xe: beam studies, sputtering | He+, Ne+, Kr+, Xe+. Xe added to CF4 gives a large Xe+ fraction (ionization potential 12 eV) | C (Sec. 1 slides 35–37), WC |

### Oxygen-containing gases

| Gas | Main uses | Ions | Sources |
|---|---|---|---|
| O2 | Resist ashing and stripping (the first and most common plasma application); resist trimming; additive to CF4 and Cl2; wall cleaning | O2+ and O+ dominant. O2 to O2+ threshold 12.2 eV. O- from dissociative attachment (3.6 eV); negative ions do not reach surfaces | C (Sec. 1 slide 38; Sec. 2 slide 12), CC (Table 2, p. 144), IT-O2, LL |

### Fluorine-containing gases

| Gas | Main uses | Ions | Sources |
|---|---|---|---|
| CF4 | Etching Si, poly-Si, SiO2, Si3N4; the worked example in every source | CF3+ dominates in low-density plasmas; CF+, CF2+, C+, F+ can dominate in high-density plasmas. No CF4+ parent ion: CF4 ionizes only dissociatively. Measured ion spectra: CF3+ far above COF2+, COF+, CF+, CHF2+, C2F5+, SiF3+ | C (Sec. 1 slide 38; Sec. 5 slides 81–84; Sec. 7 slides 30–32), CC (Fig. 31, p. 179), CO-CF4 |
| C2F6, c-C4F8, CHF3, CH2F2, CH3F | Fluorine-poor, polymer-forming gases for SiO2 and Si3N4 contact etching, heavily diluted in Ar; CH2F2 and CH3F for Si3N4 selectivity; c-C4F8 is the deposition step of the Bosch process | C2F6: fragment ions only, no parent. CHF2+ observed. (GK) c-C4F8 gives CF+, CF2+, CF3+, C2F4+, C3F5+ | C (Sec. 1 slide 27; Sec. 5 slides 14, 21, 24), CC, CO-C4F8, CO-CHF3 |
| SF6, NF3 | Si etching (isotropic, cryogenic, Bosch etch step); W etchback; chamber cleaning (SF6/O2) | (GK) SF5+ dominant, then SF3+; NF2+, NF+. SF6- from attachment | C (Sec. 1 slide 28; Sec. 4 slide 27; Sec. 6 slide 27), CC (p. 206), CO-SF6, SO-NF3 |
| HF, F2 | HF forms when H2 is added to fluorocarbon plasmas and carries F away. (GK) HF plasmas etch SiO2 and Si3N4 at cryogenic temperatures; F2 replaces NF3 in chamber cleaning | (GK) HF+, F+, H+; F2+, F+ | C (Sec. 1 slide 57) |

### Chlorine- and bromine-containing gases

| Gas | Main uses | Ions | Sources |
|---|---|---|---|
| Cl2 | Poly-Si gate etching; Al (with BCl3); III-V (Cl2/Ar); HfO2, ZrO2; Ti; Cr (with O2); Cu above 200 °C | Cl2+ and Cl+. Thresholds: Cl2 to Cl2+ 11.5 eV, Cl to Cl+ 13.0 eV. Charge transfer Cl+ + Cl2 gives Cl2+ + Cl. Cl- from attachment | C (Sec. 1 slide 27; Sec. 4 slide 32), CC (Table 3, pp. 147, 156), CO-Cl2, LL |
| HBr (Br2) | The most common Br source; Cl2/HBr is the standard Si gate etch when profile control matters; HBr/O2 resist trimming; In-containing III-V | (GK) HBr+, Br+, H+ | C (Sec. 5 slide 19; Sec. 6 slides 21–22, 33) |
| BCl3 | With Cl2, "the most commonly used" Al etch mixture; removes native Al2O3 and scavenges O; HfO2 | (GK) BCl2+ dominant, then BCl3+, BCl+, Cl+ | C (Sec. 6 slides 3–5, 24), HG (p. 418), CO-BCl3 |

### Hydrogen, nitrogen and carbon

| Gas | Main uses | Ions | Sources |
|---|---|---|---|
| H2 | Removes F as HF, making fluorocarbon chemistry polymer-forming (SiO2/Si selectivity); H atoms etch Si to SiH4 | H+, H2+, H3+ | C (Sec. 1 slide 57; Sec. 5 slide 41), HG (pp. 410–417), WC |
| N2, NH3, N2/H2 | Resist stripping on low-k films; additive (N2 forms FCN and improves Al/resist selectivity) | (GK) N2+, N+; NH3+, NH2+, NH4+ | C (Sec. 5 slide 27; Sec. 6 slide 9) |
| CH4 (and other hydrocarbons) | III-V and II-VI etching to metal alkyls | CHx+ (x = 0 to 5), H+, H2+, C2Hx+. (GK) CH5+ and C2H5+ dominate at higher pressure | C (Sec. 6 slides 34–38), SO-CH4 |

**Most important gases**, by the space all the sources give them: Ar, O2, CF4 and the other
fluorocarbons, Cl2, HBr, BCl3, SF6 and H2.

## Substrates

Materials Project IDs are given where the bulk crystal is there; every crystalline
material in this table can be found by formula at https://next-gen.materialsproject.org.
"No" means the material is amorphous, disordered or organic and has to be built (melt
and quench for amorphous films, special quasirandom structures for random alloys, a
polymer builder for resists).

| Material | Processes and gases | Products and notes | Materials Project | Sources |
|---|---|---|---|---|
| Si, poly-Si | The model system for every chemistry: F etches it spontaneously; Cl and Br need ion bombardment; H forms SiH4 | SiF4 (also Si2F6, SiF2), SiCl4 and SiCl2, SiBr4, SiH4. Fluorinated layer 10–20 Å thick | mp-149 | WC, HG, CC, C |
| SiO2 | Fluorocarbon etching (oxygen in the oxide removes the carbon film, hence the selectivity over Si); gate oxide, hard mask | SiF4, CO, CO2, COF2. Etching by Cl or Br is endothermic | Crystalline polymorphs (quartz, cristobalite); device oxides are amorphous, so no | WC, HG, CC, C |
| Si3N4, SiNx | Fluorocarbon etching (CH2F2, CH3F for nitride selectivity) | SiF4, N2, FCN | α- and β-Si3N4; amorphous SiNx:H no | C (Sec. 5) |
| Photoresist, organics | O2 ashing, trimming, N2/H2 stripping; supplies carbon to sidewalls | CO, CO2, H2O, HF | No | C (Sec. 6 slides 14–22), HG (pp. 420–422) |
| Carbon films | Fluorocarbon films deposited during oxide etching | | Diamond mp-66, graphite mp-48; amorphous films no | WC |
| Low-k SiCOH | Etched like SiO2; damaged by O2 stripping, so N2/H2 or NH3 instead | | No | C (Sec. 5 slide 27), CC (pp. 202–204) |
| High-k HfO2, ZrO2 | BCl3/Cl2 or Cl2 etching | HfCl4, ZrClx | HfO2 (monoclinic) mp-352; ZrO2 yes | C (Sec. 6 slide 24), CC (pp. 160–166) |
| SiC | F chemistry with O2 | SiF4, CO | Yes (several polytypes) | C (Sec. 5 slide 28) |
| Al, Al-Cu | BCl3/Cl2 (sometimes with N2); native Al2O3 must be removed first; F cannot etch Al (AlF3 is involatile) | Al2Cl6, AlCl3 | Al mp-134; Al-Cu solid solution no (Al2Cu yes) | C (Sec. 6 slides 2–13), HG (pp. 418–419), WC |
| W, Mo, Ta, Ti, TiN, silicides | SF6 or NF3 (W etchback); Cl or Br when the profile matters | WF6, TiCl4, oxyhalides such as WO2F2 and MoO2Cl2 | W mp-91; Mo, Ta, Ti, TiN, WSi2, TiSi2, MoSi2, CoSi2, NiSi yes | C (Sec. 1 slide 46; Sec. 6 slides 25–28) |
| Cu, Ni, Fe, Co, Pt, Au | No volatile halides at room temperature, so sputtering or damascene; Cu with Cl only above 200 °C | Cu3Cl3 | Cu mp-30; the others yes | C (Sec. 1 slide 47; Sec. 6 slide 40; Sec. 8 slide 46), CC (pp. 201–202) |
| GaAs, InP, AlGaAs, GaN; II-VI | Cl2/Ar, BCl3, HBr (for In), CH4/H2 | Ga2Cl6, InCl3 (needs about 200 °C), AsCl3 | GaAs mp-2534, GaN mp-804, InP yes; AlGaAs random alloy no | C (Sec. 6 slides 29–38), HG (pp. 416–417) |
| NbN | Superconducting films for single-photon detectors (SNSPDs), qubits and microresonators, patterned by reactive ion etching in fluorine plasmas (SF6/Ar), which roughens the sidewalls and adds microwave loss. Atomic layer etching: O2 plasma oxidizes the surface to Nb2O5, then an H2/SF6 plasma removes it, 1.77 Å per cycle at 125 °C | NbF5 | Yes | HM |
| NbP | Candidate interconnect metal: noncrystalline films thinner than 5 nm have a lower resistivity than conventional metals of the same thickness. No plasma etch is reported in these sources; Nb and P both form volatile fluorides and chlorides (GK) | NbF5, NbCl5, PF3, PF5, PCl3 (GK) | Crystalline NbP yes; the noncrystalline films no | KH |
| MoS2, WS2, MoSe2, WSe2, MoTe2 (2D transition metal dichalcogenides) | Layer-by-layer thinning and patterning of 2D semiconductors: Ar+ removes the top MoS2 layer and leaves the next one almost intact; an SF6/N2 plasma with little ion bombardment removes layers one at a time; O2 plasma oxidizes the top layer of MoS2 and of WS2 | MoO3 from O2 plasma on MoS2, removed by annealing at 500 °C | MoS2 mp-2815, WS2 mp-224; MoSe2, WSe2 and MoTe2 yes | LIU, XI, ZHU, KRG |
| Al2O3, Y2O3, quartz, stainless steel (chamber walls) | Radical recombination on walls sets radical densities: the Cl recombination probability runs from about 0.05 to 0.85 depending on the wall and its temperature | Wall coatings; sputtered wall material in the plasma | Al2O3 mp-1143, Y2O3 and quartz yes; anodized Al and stainless steel no | C (Sec. 4 slides 37–44; Sec. 8 slide 42) |

**Most important substrates:** Si, SiO2, Si3N4, photoresist, Al and W, then carbon
films, III-V compounds, TiN, Cu, low-k and high-k dielectrics.

## Ion energies, fluxes and incidence

- **Energies:** in high-density sources (inductive, ECR, helicon) the plasma potential is
  10–50 eV and the self-bias about 25 eV; capacitive RIE gives hundreds of eV, "from a few
  volts to more than 500 V" [C (Sec. 3 slides 11, 22, 33), CC (p. 193), HG (p. 381)].
  Beam studies use 0.5–5 keV [WC].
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
  and scales as the square root of the energy [CC (pp. 172–176)]. With Cl2, 1 keV Ar+
  removes 3.5–5.3 Si per ion [WC (pp. 221–243)].

## Not covered by these sources

Modern high-aspect-ratio etch gases (C4F6), atomic layer etching (beyond the NbN and MoS2
examples in the substrate table) and EUV resists.

## What this package simulates today

- **Ions:** any element as a single atom, and these molecules (`py/physics/projectiles.py`):
  O2, N2, NH2, NH3, H2, HF, F2, Cl2, Br2, HBr, CF, CF2, CF3, CHF2, C2F4, C2F5,
  C3F5, SF5, SF3, NF, NF2, BCl, BCl2, BCl3, CH4, CH3, CH2, CH and C2H5 (the main
  C2Hx+ ion). Each is simulated as the neutral molecule at its gas-phase geometry and
  injected rigid. C3F5 has no measured structure; its geometry is an estimate (see the
  comment in `projectiles.py`).
- **Ions without a stable neutral form** (H3+, NH4+, CH5+) have no entry. Below
  about 1 keV the energy of a molecular ion is shared by mass, so H3+ can be run as H
  atoms with a third of the ion energy each.
- **Radicals:** off by default. Any element or molecule of the registry can arrive as a
  thermal radical between the ions, with a radical breakdown and a number of radicals
  per ion set in `run.sh` (README, Radicals).
- **Ions in the tables above that are not in the registry:** the other C2Hx+ ions, and
  COF2+, COF+ and SiF3+ from the measured CF4 spectra, which come from etch products
  and the chamber walls rather than the feed gas. Each takes one entry in `PROJECTILES`.
- **Example substrates:** Si(100), W(100), diamond C(100), alpha-quartz SiO2(0001),
  beta-Si3N4(0001), 3C-SiC(100), Al(100), Cu(100), TiN(100), GaAs(100), InP(100),
  wurtzite GaN(0001) and 2H-WS2 (`py/structures/`; README, Example substrates).
