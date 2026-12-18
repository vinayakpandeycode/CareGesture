# Gesture Dataset Collection Guide

Collect consented, de-identified demo samples only. Do not collect names or medical identifiers.

## Classes

- Assistance
- Water
- Food
- Comfort
- Discomfort
- Neutral

## Procedure

1. Obtain informed consent and explain that the system is not an emergency or clinical tool.
2. Assign an anonymous participant/session ID and record it in the CSV.
3. Collect several angles, distances, seated positions, lighting conditions, and limited-motion variants.
4. Include no-hand and uncertain-hand samples as neutral data.
5. Split evaluation by participant or session, never by random individual frames.
6. Store raw video only if consent explicitly permits it; prefer derived 63-value landmark features.

## CSV schema

The app writes `participant_id`, `session_id`, `gesture`, and `f0` through `f62`.
