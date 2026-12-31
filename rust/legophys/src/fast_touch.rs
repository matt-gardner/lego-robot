//! What the contact finder of the real-time step (pile/fast_contacts.rs) hands to its solver.
use crate::V;

/// Two bodies touching along one plane. Body 0 is the table with the walls, then come the pieces, then the arm's links.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Touch {
    /// The lower number first.
    pub pair: [u32; 2],
    /// Unit, from the first body towards the second.
    pub normal: V,
    pub friction: f64,
    pub count: u8,
    pub points: [Spot; 4],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Spot {
    /// From the bodies' centres of mass (a link: from its frame's origin), along the world's axes, mm.
    pub arms: [V; 2],
    /// Below 0 where they overlap, mm.
    pub gap: f64,
    /// The same as long as this is the same place on both bodies; unique within the pair.
    pub id: u32,
}

impl Default for Spot {
    fn default() -> Self {
        Spot { arms: [V::zeros(); 2], gap: 0., id: 0 }
    }
}
