#![recursion_limit = "256"]
//! Ark Nova Route B pure-Rust rule engine core (Slice 1: 2p Marine + Draft + Promo + map0).

pub mod abilities;
pub mod actions;
pub mod data;
pub mod determinize;
pub mod draft;
pub mod effects;
pub mod engine;
pub mod hex;
pub mod ids;
pub mod marine;
pub mod public_events;
pub mod public_history;
pub mod rng;
pub mod scoring;
pub mod sponsors;
pub mod state;
pub mod tables;

pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SLICE_SCOPE: &str = "2p-marine-draft-promo-map0";
pub const ORACLE_EXPECTED_SHA256: &str =
    "2ed3b93d7907f18f59b82b103d55ae07f59078824e9cd18e93dd7edc4080e32d";

#[cfg(test)]
mod tests {
    use crate::data::game_data;
    use crate::hex::Zoo;
    use crate::ids::{BuildingKind, CardId, N_CARDS, N_CELLS};

    #[test]
    fn loads_full_catalog_and_map0() {
        let gd = game_data();
        assert_eq!(gd.cards.len(), N_CARDS);
        assert_eq!(gd.map0().cells.len(), N_CELLS);
        assert_eq!(gd.id_str(gd.special.c281), "281");
        assert_eq!(gd.id_str(gd.special.c561), "561");
        // Verify initial deck counts (296 marine = 160 animals + 80 sponsors + 26 non-base projects + 13 base + 17 endgame)
        assert_eq!(gd.initial_marine_deck_base.len(), 266);
        assert_eq!(gd.initial_promo_deck_cards.len(), 3);
        assert_eq!(gd.initial_final_deck.len(), 17);
        assert_eq!(gd.initial_base_projects.len(), 13);
    }

    #[test]
    fn zoo_basic_placement_and_sawing() {
        let gd = game_data();
        let mut zoo = Zoo::new();
        let spots = zoo.legal_placements(
            gd.map0(),
            BuildingKind::Enclosure,
            2,
            false,
            0,
            0,
            0,
            true,
            false,
            false,
        );
        assert!(!spots.is_empty());
        let (b0, _) = zoo.place(
            gd.map0(),
            BuildingKind::Enclosure,
            2,
            spots[0],
            CardId::NONE,
        );
        assert_eq!(zoo.occupied_cell_count(), 2);
        zoo.remove_empty_enclosure(&gd.map0().bits, b0);
        assert_eq!(zoo.occupied_cell_count(), 0);
        assert_eq!(zoo.buildings[b0 as usize].kind, BuildingKind::Removed);
    }
}
