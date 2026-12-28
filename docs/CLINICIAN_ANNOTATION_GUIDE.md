# Knee-SAE Clinician Annotation Guide

**Version:** implant-enhanced Markdown guide  
**Use case:** Sparse Autoencoder (SAE) feature review for knee X-ray classification / Knee-XRAI research

This guide explains how clinicians, orthopaedic reviewers, or radiology reviewers should fill the SAE feature annotation sheet.

The goal is to label the **local image pattern** detected by one sparse autoencoder feature, not to diagnose the whole radiograph.

---

## Core Question

For each contact sheet, answer:

> What local visual cue is this SAE latent detecting at the red box or inset?

Do **not** answer:

> What KL grade is this knee?

Avoid global labels such as:

- Stage 4 OA
- KL grade 4
- severe osteoarthritis
- diseased knee
- normal knee
- post-operative knee
- arthroplasty case

Prefer local radiographic cue labels such as:

- medial joint-space narrowing
- lateral joint-space narrowing
- marginal osteophyte contour
- subchondral sclerosis band
- tibial plateau cortical edge
- femoral condyle texture
- tibial spine / intercondylar eminence
- intercondylar notch
- crop boundary contrast
- background padding artifact
- femoral component edge
- tibial tray / baseplate edge
- patellar button contour
- fixation screw head
- intramedullary nail / rod edge
- plate-and-screw fixation hardware

---

## Review Workflow

1. Open the feature contact sheet.
2. Look first at the red boxes and zoomed insets.
3. Check whether the same local pattern repeats across examples.
4. Use the `L` or `R` image side metadata only to help decide medial versus lateral.
5. Check whether the red box is on **native knee anatomy**, **internal orthopaedic hardware**, or **external/non-anatomical artifact**.
6. Fill the human-review columns.
7. Treat MedGemma output, if present, as a draft suggestion only.

---

## Annotation Columns

### `status`

Use one of:

| Value | Meaning |
|---|---|
| `accepted` | Clear repeated visual cue with usable label. This can include real anatomy or a consistent internal implant/hardware cue. |
| `uncertain` | Possible cue, but localization or consistency is imperfect. |
| `artifact` | Feature mainly detects padding, border, external label, external marker, or acquisition artifact. |
| `needs_second_review` | Reviewer is unsure and wants another clinician to inspect it. |
| `reject` | No coherent visual pattern. |

**Important implant rule:**  
Internal orthopaedic implants should usually be labeled as a **real radiographic cue**, not as `artifact`, if the red boxes consistently localize to the implant itself. However, because implants can strongly confound OA classification, they should usually receive `pathology_relevance = none` or `low` and `artifact_risk = medium` or `high`, depending on whether the feature appears to exploit the hardware as a shortcut.

Use `artifact` for **external** objects such as side markers, text labels, ruler markers, padding, crop borders, black background, or acquisition/cropping effects.

---

### `label_hypothesis`

Write a short local feature name.

Good native-anatomy examples:

- medial tibiofemoral joint-space narrowing
- lateral tibial plateau margin
- marginal osteophyte contour
- tibial plateau marginal osteophyte
- femoral condyle marginal osteophyte
- tibial spine / intercondylar eminence osteophyte
- subchondral sclerosis band
- subchondral cyst-like lucency
- bony remodeling / articular surface flattening
- intercondylar eminence / tibial spine
- femoral condyle trabecular texture
- tibial plateau cortical edge
- central intercondylar notch
- patellar or femoral crop boundary
- background padding artifact
- text or marker artifact
- nonspecific bone texture
- heterogeneous / nonspecific activation

Good implant/hardware examples:

- total knee arthroplasty femoral component edge
- total knee arthroplasty tibial tray / baseplate
- total knee arthroplasty tibial stem
- patellar resurfacing button contour
- unicompartmental knee arthroplasty component edge
- fixation screw head
- plate-and-screw fixation hardware
- intramedullary nail / rod edge
- cerclage wire or surgical wire
- staple fixation hardware
- ACL reconstruction interference screw
- ACL reconstruction femoral/tibial tunnel hardware
- external fixation pin projection
- implant-bone interface line
- metallic hardware high-contrast edge

Bad examples:

- Stage 4 OA
- KL grade 4
- severe osteoarthritis
- arthritic knee
- normal knee
- replacement knee
- operated knee
- post-surgery knee

If the implant type is not clear, use a broader local label, for example:

- internal orthopaedic hardware, type unclear
- metallic implant edge, type unclear
- fixation hardware, location unclear

---

### `anatomy_region`

Use the most specific region visible.

Recommended native-anatomy vocabulary:

- medial tibiofemoral joint space
- lateral tibiofemoral joint space
- medial tibial plateau
- lateral tibial plateau
- medial femoral condyle
- lateral femoral condyle
- intercondylar notch
- tibial spine / intercondylar eminence
- subchondral bone
- tibial plateau margin
- femoral condyle margin
- image border / crop boundary
- background / padding

Recommended implant/hardware vocabulary:

- femoral arthroplasty component
- tibial arthroplasty tray / baseplate
- tibial arthroplasty stem
- patellar resurfacing component
- medial unicompartmental arthroplasty component
- lateral unicompartmental arthroplasty component
- distal femur fixation hardware
- proximal tibia fixation hardware
- intramedullary nail / rod region
- plate-and-screw construct
- screw head / screw shaft
- ACL reconstruction hardware / tunnel region
- implant-bone interface
- internal orthopaedic hardware, location unclear
- external marker / non-anatomical object

If the compartment is unclear, write:

- tibiofemoral joint space, compartment unclear
- tibial plateau margin, side unclear
- femoral condyle region, side unclear
- implant/hardware region, side unclear

---

### `pathology_relevance`

Use:

| Value | Meaning |
|---|---|
| `high` | Clear OA-relevant feature such as joint-space narrowing, osteophyte, sclerosis, or bony deformity. |
| `medium` | Possibly OA-relevant anatomy or texture, but not clearly pathological. |
| `low` | Anatomical landmark, positioning cue, contrast pattern, nonspecific texture, or an implant-adjacent cue that may indirectly reflect prior surgery but is not an OA sign. |
| `none` | Padding, border, text, marker, background, non-anatomical artifact, or implant/hardware cue without direct OA morphology. |

**Implant relevance rule:**  
Most implant/hardware cues should be labeled `none` or `low` for OA pathology relevance. Do not label an implant as `high` simply because the patient may have had severe OA before surgery. The SAE feature is being reviewed for the local cue visible in the red box, not the clinical reason for surgery.

Possible exceptions requiring careful review:

- Periprosthetic osteolysis or lucency pattern around implant-bone interface
- Periprosthetic fracture line
- Implant loosening pattern
- Severe post-operative alignment abnormality
- Clearly visible bony deformity adjacent to hardware

For these exceptions, use `needs_second_review` unless the local sign is obvious and repeatedly present.

---

### `artifact_risk`

Use:

| Value | Meaning |
|---|---|
| `low` | Mostly real native anatomy. |
| `medium` | Could be anatomy, implant edge, crop effect, contrast effect, positioning effect, or acquisition artifact. |
| `high` | Mostly padding, image border, text marker, repeated crop location, black background, or a strong shortcut cue such as recurrent metallic hardware unrelated to OA morphology. |

**Implant artifact-risk rule:**  
Internal implants are real radiographic findings, but for an OA classifier they can behave as shortcut/confounding cues. Use:

- `medium` if the feature consistently detects an implant component but the cue is local and interpretable.
- `high` if the feature appears to classify based mainly on metallic hardware, repeated post-operative cases, extreme contrast edges, or hardware-associated cropping rather than knee OA morphology.

---

### `reviewer_notes`

Write one concise sentence explaining the decision.

Native-anatomy examples:

- Red boxes consistently localize to the narrowed medial tibiofemoral joint space.
- Red boxes consistently localize to a marginal osteophyte along the medial tibial plateau rim.
- Activation follows a dense subchondral sclerosis band beneath the medial tibial plateau.
- Red boxes repeatedly mark osteophyte-like spurring of the tibial spine / intercondylar eminence.
- Red boxes localize to flattening and remodeling of the medial tibial plateau articular surface.
- Red boxes repeatedly mark a focal subchondral lucency, possibly cyst-like change, but confidence is limited.
- Red boxes mostly mark the tibial spine / intercondylar eminence rather than the joint line.
- Examples are heterogeneous; feature may reflect a general high-contrast bone edge.
- Activation is mainly on black padding or crop border, likely artifact.
- Red boxes localize to the tibial plateau margin, but medial versus lateral is unclear.
- Red boxes include both joint-space narrowing and marginal osteophyte, but the dominant repeated cue is the osteophyte contour.
- Activation is OA-related but heterogeneous across JSN, osteophyte, and sclerosis cues, so a specific label is uncertain.

Implant/hardware examples:

- Red boxes consistently localize to the femoral component edge of a total knee arthroplasty rather than native OA morphology.
- Activation follows the tibial tray/baseplate contour, suggesting an internal implant cue and potential classifier shortcut.
- Red boxes focus on fixation screw heads in the proximal tibia, not the tibiofemoral joint space.
- Feature detects high-contrast metallic hardware; pathology relevance to OA is none and confounding risk is high.
- Implant type is unclear, but activation repeatedly marks internal radiopaque hardware.

---


## OA Cardinal Sign Reading Guidance

This section expands the reviewer vocabulary for native-knee osteoarthritis cues. Use these labels only when the red boxes repeatedly localize to the **local radiographic sign**, not simply because the whole knee has a high KL grade.

### 1. Joint-Space Narrowing (JSN)

Use when the activation localizes to loss of radiographic joint space between the femoral condyle and tibial plateau.

Recommended labels:

- medial tibiofemoral joint-space narrowing
- lateral tibiofemoral joint-space narrowing
- near bone-on-bone joint-space narrowing
- asymmetric tibiofemoral joint-space narrowing
- tibiofemoral joint-space narrowing, compartment unclear

Recommended notes:

- Red boxes consistently localize to the narrowed medial tibiofemoral joint space.
- Red boxes mark near bone-on-bone narrowing of the tibiofemoral compartment.
- Red boxes localize to tibiofemoral joint-space narrowing, but medial versus lateral is unclear.

### 2. Marginal Osteophytes

Use when the activation localizes to bony spur-like outgrowth at the joint margins. Do not label every sharp cortical edge as an osteophyte unless there is a repeated spur or beak-like contour.

Recommended labels:

- medial tibial plateau marginal osteophyte
- lateral tibial plateau marginal osteophyte
- medial femoral condyle marginal osteophyte
- lateral femoral condyle marginal osteophyte
- tibial spine / intercondylar eminence osteophyte
- patellofemoral marginal osteophyte
- marginal osteophyte contour, side unclear

Recommended notes:

- Red boxes consistently localize to a marginal osteophyte along the medial tibial plateau rim.
- Activation follows a beak-like osteophyte contour at the femoral condyle margin.
- Red boxes repeatedly mark osteophyte-like spurring of the tibial spine / intercondylar eminence.
- Red boxes localize to a marginal osteophyte contour, but the compartment side is unclear.

### 3. Subchondral Sclerosis

Use when the activation follows a dense, bright subchondral band immediately beneath the articular surface, especially near a narrowed compartment.

Recommended labels:

- medial tibial plateau subchondral sclerosis
- lateral tibial plateau subchondral sclerosis
- medial femoral condyle subchondral sclerosis
- lateral femoral condyle subchondral sclerosis
- tibiofemoral subchondral sclerosis band, compartment unclear

Recommended notes:

- Activation follows a dense subchondral sclerosis band beneath the medial tibial plateau.
- Red boxes consistently localize to subchondral sclerosis adjacent to the narrowed tibiofemoral joint space.
- Red boxes mark increased subchondral density, but the compartment side is unclear.

### 4. Subchondral Cyst-like Lucency / Geode-like Change

Use cautiously. Small lucencies can be noise, trabecular texture, or projection effects. Prefer `uncertain` unless the finding is repeated and anatomically plausible.

Recommended labels:

- subchondral cyst-like lucency
- geode-like subchondral lucency
- focal subchondral radiolucency, uncertain

Recommended notes:

- Red boxes repeatedly mark a focal subchondral lucency, possibly cyst-like change, but confidence is limited.
- Activation may reflect trabecular texture rather than a true subchondral cyst-like lesion.

### 5. Bony Remodeling, Attrition, or Deformity

Use when the activation localizes to flattening, cortical irregularity, articular surface remodeling, or deformity related to advanced OA morphology.

Recommended labels:

- medial tibial plateau bony remodeling / flattening
- femoral condyle articular surface irregularity
- tibiofemoral bony deformity
- articular surface attrition
- cortical irregularity at joint margin

Recommended notes:

- Red boxes localize to flattening and remodeling of the medial tibial plateau articular surface.
- Activation marks irregular bony contour at the femoral condyle margin, consistent with remodeling rather than a simple edge.
- Red boxes focus on advanced bony deformity adjacent to the tibiofemoral joint.

### Dominant-Cue Rule for Mixed OA Signs

If the red box contains more than one OA sign, annotate the **dominant local cue** rather than listing the whole disease pattern.

Examples:

- If the box covers narrowed joint space and a small osteophyte, choose the feature that occupies the center of activation.
- If the box covers sclerosis and joint-space narrowing, label sclerosis only when the dense subchondral band is the repeated target.
- If examples mix JSN, osteophytes, and sclerosis without one dominant repeated pattern, use `uncertain` or `heterogeneous / nonspecific OA-related activation`.

Recommended notes:

- Red boxes include both joint-space narrowing and marginal osteophyte, but the dominant repeated cue is the osteophyte contour.
- Examples show mixed OA findings; feature may reflect a broader OA-related high-contrast joint-margin pattern.
- Activation is OA-related but heterogeneous across JSN, osteophyte, and sclerosis cues, so a specific label is uncertain.

### Combined Cardinal OA Sign Rule

Use this when the red box repeatedly captures **joint-space narrowing, marginal osteophyte, and subchondral sclerosis together in the same local tibiofemoral compartment**. This is acceptable when the feature appears to detect a coherent local OA morphology cluster, not merely because the whole radiograph has a high KL grade.

Recommended labels:

- combined tibiofemoral OA morphology: JSN + osteophyte + sclerosis
- medial compartment combined OA signs
- lateral compartment combined OA signs
- mixed OA cardinal signs, compartment unclear

Recommended notes:

- Red boxes consistently capture the OA triad of joint-space narrowing, marginal osteophyte, and subchondral sclerosis in the medial tibiofemoral compartment.
- Red boxes localize to combined OA morphology with JSN, osteophyte contour, and adjacent subchondral sclerosis, rather than a single isolated sign.
- Activation repeatedly covers clustered OA cardinal signs, but the dominant component varies across examples.
- Red boxes show JSN, osteophyte, and sclerosis together, but compartment side is unclear.
- Examples contain all three cardinal OA signs, but localization is broad; label as `uncertain` if the cue is not consistently centered on the same local pattern.

Recommended annotation pattern:

| Column | Usual value |
|---|---|
| `status` | `accepted` if the same combined local OA pattern repeats; `uncertain` if components vary across examples |
| `label_hypothesis` | Use a combined OA label only when JSN, osteophyte, and sclerosis are all visible in the red-box region |
| `pathology_relevance` | `high` |
| `artifact_risk` | `low` if native anatomy is clear; `medium` if crop/contrast or implant overlap may contribute |

---
## Orthopaedic Implant Reading Guidance

This section helps reviewers recognize common orthopaedic implants and avoid confusing them with OA features or external artifacts.

### 1. Total Knee Arthroplasty (TKA)

Common visible components on AP knee radiographs:

- **Femoral component:** curved metallic contour over distal femoral condyles.
- **Tibial tray / baseplate:** horizontal metallic platform on the proximal tibia.
- **Tibial stem:** vertical metallic extension projecting into the tibial shaft, if present.
- **Patellar button:** radiopaque or component-related contour behind the patella, more obvious on lateral views but may appear partially on AP depending on projection.
- **Cement mantle or interface line:** radiodense cement or linear interface around components.

Suggested labels:

- `total knee arthroplasty femoral component edge`
- `total knee arthroplasty tibial tray / baseplate`
- `total knee arthroplasty tibial stem`
- `patellar resurfacing button contour`
- `implant-bone interface line`

Recommended annotation pattern:

| Column | Usual value |
|---|---|
| `status` | `accepted` if consistent, `uncertain` if mixed |
| `pathology_relevance` | `none` or `low` |
| `artifact_risk` | `medium` or `high` |

Do not label TKA features as `medial joint-space narrowing` or `osteophyte` unless the red box clearly targets native OA morphology outside the implant.

---

### 2. Unicompartmental Knee Arthroplasty (UKA)

Common visible patterns:

- Metallic component limited to one tibiofemoral compartment.
- Usually medial, but may be lateral.
- Component edges can look like very sharp high-contrast cortical or joint-line contours.

Suggested labels:

- `medial unicompartmental arthroplasty component edge`
- `lateral unicompartmental arthroplasty component edge`
- `unicompartmental arthroplasty tibial component`
- `unicompartmental arthroplasty femoral component`

If the side is unclear:

- `unicompartmental arthroplasty component, side unclear`

Recommended note:

- Red boxes localize to a compartmental arthroplasty component rather than native joint-space narrowing.

---

### 3. Plates, Screws, Nails, and Trauma Fixation Hardware

Common visible patterns:

- **Plate-and-screw construct:** long metallic plate with multiple circular screw heads along distal femur or proximal tibia.
- **Screw head / screw shaft:** round or linear high-density hardware.
- **Intramedullary nail / rod:** long central metallic rod in femoral or tibial shaft.
- **Cerclage wire / surgical wire:** thin curved metallic line around bone.
- **Staple fixation hardware:** U-shaped or bracket-like metallic object near bone.
- **External fixation pin projection:** metallic pin crossing soft tissue/bone region; may be internal projection from external hardware.

Suggested labels:

- `plate-and-screw fixation hardware`
- `fixation screw head`
- `fixation screw shaft`
- `distal femur fixation hardware`
- `proximal tibia fixation hardware`
- `intramedullary nail / rod edge`
- `cerclage wire or surgical wire`
- `staple fixation hardware`
- `external fixation pin projection`

Recommended annotation pattern:

| Column | Usual value |
|---|---|
| `status` | `accepted` if repeated hardware cue is clear |
| `pathology_relevance` | `none` or `low` |
| `artifact_risk` | `medium` or `high` |

Use `needs_second_review` if the red box might be detecting a fracture line, loosening, infection-related lucency, or periprosthetic bone abnormality rather than the hardware itself.

---

### 4. ACL Reconstruction Hardware and Bone Tunnels

Common visible patterns:

- Interference screws in femoral or tibial tunnel.
- Cortical button or small fixation device near distal femur.
- Tibial tunnel or femoral tunnel as linear/oval lucent tract.
- Hardware/tunnel may overlap with intercondylar notch or tibial spine region.

Suggested labels:

- `ACL reconstruction interference screw`
- `ACL reconstruction tibial tunnel region`
- `ACL reconstruction femoral tunnel region`
- `ACL reconstruction cortical button`
- `ACL reconstruction hardware / tunnel region`

Annotation caution:

- Do not label ACL tunnel hardware as `tibial spine` or `intercondylar notch` if the red box is clearly centered on surgical hardware or a tunnel.
- Use `artifact_risk = medium` if the finding is a real internal hardware cue.
- Use `artifact_risk = high` if it appears to be a dataset shortcut unrelated to OA morphology.

---

### 5. Implant-Bone Interface and Periprosthetic Patterns

Sometimes the SAE feature may activate around the interface between implant and bone rather than the implant itself.

Possible labels:

- `implant-bone interface line`
- `periprosthetic lucency, possible`
- `periprosthetic sclerosis, possible`
- `cement-bone interface`
- `hardware-adjacent bone texture`

Recommended action:

| Pattern | Recommended annotation |
|---|---|
| Clean component edge only | `pathology_relevance = none`, `artifact_risk = medium/high` |
| Interface line without clear abnormality | `pathology_relevance = low`, `artifact_risk = medium` |
| Possible loosening/lucency/fracture | `status = needs_second_review` |
| Clear repeated periprosthetic abnormality | `status = accepted` or `needs_second_review`, with concise local label |

Do not diagnose implant failure from the SAE sheet alone. The annotation should describe the local visual cue.

---

## Distinguishing Internal Implants From External Artifacts

| Finding | Treat as | Example label |
|---|---|---|
| TKA femoral/tibial component | Internal implant cue | `total knee arthroplasty femoral component edge` |
| Plate/screw/nail inside bone | Internal implant cue | `plate-and-screw fixation hardware` |
| ACL interference screw/tunnel | Internal post-surgical cue | `ACL reconstruction interference screw` |
| Side marker, text, ruler, skin marker | External artifact | `text or marker artifact` |
| Black padding/crop border | Image artifact | `background padding artifact` |
| Repeated edge of scanned film/collimation | Acquisition artifact | `image border / crop boundary` |

Internal implants can be marked `accepted` when coherent, but their OA relevance is usually `none` or `low`. External artifacts should usually be marked `artifact`.

---

## Medial Versus Lateral Guidance

Filename side markers:

- `L` means left knee.
- `R` means right knee.

Use this only as supporting metadata. The red box location is more important than the filename.

Under the usual frontal knee radiograph display convention:

- Left-knee medial compartment often appears on image-left.
- Right-knee medial compartment often appears on image-right.

If the visual location and side metadata disagree, or if examples are mixed, avoid overclaiming. Use:

- compartment unclear
- side unclear
- low confidence

For implants, only assign medial/lateral when the component or hardware location is clear. Otherwise use:

- implant/hardware region, side unclear
- unicompartmental arthroplasty component, side unclear
- fixation hardware, location unclear

---

## Consistency Rules

Use these rules when judging whether a feature is coherent:

| Pattern Across Examples | Recommended Action |
|---|---|
| At least 6 of 8 examples show the same local cue | Use a specific label and `accepted`. |
| 4 to 5 of 8 examples show the same cue | Use a broader label and `uncertain`. |
| Fewer than 4 of 8 examples match | Use `needs_second_review` or `heterogeneous / nonspecific activation`. |
| Mostly padding, border, text, or background | Use `artifact`. |
| Mostly internal implant/hardware with repeated same component | Use implant-specific label and usually `accepted`, with `pathology_relevance = none/low`. |
| Mixed native OA feature and implant shortcut | Use `uncertain` or `needs_second_review`; mention mixed cue in notes. |

---

## Recommended Output Style For Each Feature

When reporting one feature, use this compact format:

| Column | Annotation |
|---|---|
| `status` |  |
| `label_hypothesis` |  |
| `anatomy_region` |  |
| `pathology_relevance` |  |
| `artifact_risk` |  |
| `reviewer_notes` |  |

Optional interpretation block:

```text
Feature ID:
Visual pattern:
Repeated cue:
Main concern:
Research decision:
Confidence:
```

---

## Relationship To MedGemma

MedGemma is a draft assistant, not the final annotator.

Use MedGemma for:

- wording suggestions
- possible anatomy-region suggestions
- possible artifact warnings
- reviewer-note drafts

Do not use MedGemma as the final label source without human correction. In this project, MedGemma tended to collapse many distinct features into generic phrases such as `medial joint-space narrowing`.

Final scientific labels should come from clinician review of the contact sheets.

---

## Quick Label Bank

### OA-relevant native features

- medial tibiofemoral joint-space narrowing
- lateral tibiofemoral joint-space narrowing
- marginal osteophyte contour
- tibial spine / intercondylar eminence osteophyte
- subchondral sclerosis band
- subchondral bone texture
- femoral condyle deformity
- tibial plateau deformity

### Non-pathological anatomy / positioning cues

- tibial plateau cortical edge
- femoral condyle margin
- intercondylar notch
- tibial spine / intercondylar eminence
- patellar overlap / projection
- nonspecific bone texture
- high-contrast cortical margin

### Implant and hardware cues

- total knee arthroplasty femoral component edge
- total knee arthroplasty tibial tray / baseplate
- total knee arthroplasty tibial stem
- patellar resurfacing button contour
- unicompartmental arthroplasty component edge
- fixation screw head
- plate-and-screw fixation hardware
- intramedullary nail / rod edge
- cerclage wire or surgical wire
- staple fixation hardware
- ACL reconstruction interference screw
- ACL reconstruction tunnel hardware
- implant-bone interface line
- metallic hardware high-contrast edge

### Artifacts / confounders

- image border / crop boundary
- background padding artifact
- text or marker artifact
- external radiopaque marker
- exposure / contrast artifact
- repeated crop-location shortcut
- heterogeneous / nonspecific activation
