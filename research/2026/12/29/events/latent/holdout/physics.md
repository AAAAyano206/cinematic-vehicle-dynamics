# Sealed model notes

Each case has one translational coordinate; the internal state does not add a mechanical degree of freedom. The prescribed constant acceleration toward the plane is an external load and is absent from the reported contact-force channel.

- `omega` uses a dissipative-work history with cooling, a stiffness response, damping response and bounded nonlinear contact backbone. Heat normalizes the realized damping work at the current contact state. The hidden state starts cold in every row and continues to cool in free flight.
- `sigma` uses a primary spring and a secondary shoulder with clearance. Loaded closing motion advances its irreversible seating state; this increases the shoulder clearance and weakens its elastic contribution. The fixed primary contact plane is unchanged. The seating history is retained in free flight and at later contacts.

`plant.py` is the canonical specification, with all coefficients materialized inline. Multipliers enter stiffness and damping separately. Both plants return zero reaction at the initial node and at every sampled node with nonpositive penetration. Contact is compression-only, and each force sample is paired with the beginning of its integration interval. Speed is advanced before position. State arrays include the terminal node at 0.32 seconds. Position, speed and force are respectively metres, metres per second and newtons.

The model is designed so that rebound under the constant external load can return to the plane within the observation interval for smaller incident velocities, whereas longer rebound flights can end with the gap still open. Unloading, geometric separation and any renewed contact are governed by state, without scheduled event times. An open gap at the final node is right-censored for later recontact. These are analytic design expectations; no benchmark covariates were drawn, no trajectory was executed, and no event bins were inspected before sealing.
