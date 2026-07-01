# Knee-SAE Clinician Annotation Guide

This guide explains how clinicians, orthopaedic reviewers, or radiology reviewers should fill the SAE feature annotation sheet.

The goal is to label the local image pattern detected by one sparse autoencoder feature, not to diagnose the whole radiograph.

## Core Question

For each contact sheet, answer:

> What local visual cue is this SAE latent detecting at the red box or inset?

Do not answer:

> What KL grade is this knee?

Avoid global labels such as:

- Stage 4 OA
- KL grade 4
- severe osteoarthritis
- diseased knee
- normal knee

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

## Review Workflow

1. Open the feature contact sheet.
2. Look first at the red boxes and zoomed insets.
3. Check whether the same local pattern repeats across examples.
4. Use the `L` or `R` image side metadata only to help decide medial versus lateral.
5. Fill the human-review columns.
6. Treat MedGemma output, if present, as a draft suggestion only.

## Annotation Columns

### `status`

Use one of:

| Value | Meaning |
|---|---|
| `accepted` | Clear repeated visual cue with usable label. |
| `uncertain` | Possible cue, but localization or consistency is imperfect. |
| `artifact` | Feature mainly detects padding, border, label, marker, or acquisition artifact. |
| `needs_second_review` | Reviewer is unsure and wants another clinician to inspect it. |
| `reject` | No coherent visual pattern. |

### `label_hypothesis`

Write a short local feature name.

Good examples:

- medial tibiofemoral joint-space narrowing
- lateral tibial plateau margin
- marginal osteophyte contour
- subchondral sclerosis band
- intercondylar eminence / tibial spine
- femoral condyle trabecular texture
- tibial plateau cortical edge
- central intercondylar notch
- patellar or femoral crop boundary
- background padding artifact
- text or marker artifact
- nonspecific bone texture
- heterogeneous / nonspecific activation

Bad examples:

- Stage 4 OA
- KL grade 4
- severe osteoarthritis
- arthritic knee
- normal knee

### `anatomy_region`

Use the most specific region visible.

Recommended vocabulary:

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

If the compartment is unclear, write:

- tibiofemoral joint space, compartment unclear
- tibial plateau margin, side unclear
- femoral condyle region, side unclear

### `pathology_relevance`

Use:

| Value | Meaning |
|---|---|
| `high` | Clear OA-relevant feature such as joint-space narrowing, osteophyte, sclerosis, or bony deformity. |
| `medium` | Possibly OA-relevant anatomy or texture, but not clearly pathological. |
| `low` | Anatomical landmark, positioning cue, contrast pattern, or nonspecific texture. |
| `none` | Padding, border, text, marker, background, or non-anatomical artifact. |

### `artifact_risk`

Use:

| Value | Meaning |
|---|---|
| `low` | Mostly real anatomy. |
| `medium` | Could be anatomy, crop effect, contrast effect, or acquisition artifact. |
| `high` | Mostly padding, image border, text marker, repeated crop location, or black background. |

### `reviewer_notes`

Write one concise sentence explaining the decision.

Examples:

- Red boxes consistently localize to the narrowed medial tibiofemoral joint space.
- Red boxes mostly mark the tibial spine / intercondylar eminence rather than the joint line.
- Examples are heterogeneous; feature may reflect a general high-contrast bone edge.
- Activation is mainly on black padding or crop border, likely artifact.
- Red boxes localize to the tibial plateau margin, but medial versus lateral is unclear.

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

## Consistency Rules

Use these rules when judging whether a feature is coherent:

| Pattern Across Examples | Recommended Action |
|---|---|
| At least 6 of 8 examples show the same local cue | Use a specific label and `accepted`. |
| 4 to 5 of 8 examples show the same cue | Use a broader label and `uncertain`. |
| Fewer than 4 of 8 examples match | Use `needs_second_review` or `heterogeneous / nonspecific activation`. |
| Mostly padding, border, text, or background | Use `artifact`. |

## Relationship To MedGemma

MedGemma is a draft assistant, not the final annotator.

Use MedGemma for:

- wording suggestions
- possible anatomy-region suggestions
- possible artifact warnings
- reviewer-note drafts

Do not use MedGemma as the final label source without human correction. In this project, MedGemma tended to collapse many distinct features into generic phrases such as `medial joint-space narrowing`.

Final scientific labels should come from clinician review of the contact sheets.
