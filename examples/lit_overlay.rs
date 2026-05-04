//! Demonstrates a transparent overlay drawn on top of a splat cloud.
//!
//!     cargo run --release --example lit_overlay
//!
//! Scene: a butterfly splat, an opaque cube, and an additive-blended quad
//! overlapping both. Splat clouds queue with `f32::NEG_INFINITY` sort
//! distance so they always draw first in the transparent phase; the
//! additive overlay therefore composites on top from every camera angle
//! without needing `depth_bias` on the overlay material.

use bevy::prelude::*;
use bevy_spark::{SparkPlugin, SplatCloud, SplatCoordinateConvention, Splats};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "bevy_spark — lit_overlay".into(),
                resolution: (1280u32, 720u32).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(SparkPlugin)
        .insert_resource(ClearColor(Color::srgb(0.02, 0.02, 0.03)))
        .insert_resource(GlobalAmbientLight {
            brightness: 250.0,
            ..default()
        })
        .add_systems(Startup, setup)
        .add_systems(Update, orbit_camera)
        .run();
}

#[derive(Component)]
struct Orbit {
    radius: f32,
    height: f32,
    target: Vec3,
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    asset_server: Res<AssetServer>,
) {
    let splats: Handle<Splats> = asset_server.load("butterfly.spz");
    let scene_center = Vec3::new(0.0, 0.0, -2.5);

    commands.spawn((
        SplatCloud { handle: splats },
        SplatCoordinateConvention::YDown,
        Transform::from_translation(scene_center).with_scale(Vec3::splat(1.4)),
        Name::new("Splat cloud (environment)"),
    ));

    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.45, 0.45, 0.45))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.85, 0.2, 0.2),
            perceptual_roughness: 0.6,
            ..default()
        })),
        Transform::from_translation(scene_center + Vec3::new(0.0, 0.0, 0.4)),
        Name::new("Opaque cube inside splat volume"),
    ));

    commands.spawn((
        Mesh3d(meshes.add(Rectangle::new(1.6, 1.2))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            alpha_mode: AlphaMode::Add,
            depth_bias: 0.0,
            unlit: true,
            ..default()
        })),
        Transform::from_translation(scene_center + Vec3::new(0.0, 0.0, 0.6)),
        Name::new("Additive overlay (no depth_bias)"),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 5_000.0,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -1.0, -0.6, 0.0)),
    ));

    commands.spawn((
        Camera3d::default(),
        Msaa::Off,
        Transform::from_xyz(0.0, 0.6, 0.0).looking_at(scene_center, Vec3::Y),
        Orbit {
            radius: 2.6,
            height: 0.6,
            target: scene_center,
        },
    ));
}

fn orbit_camera(time: Res<Time>, mut query: Query<(&mut Transform, &Orbit)>) {
    let t = time.elapsed_secs() * 0.35;
    for (mut transform, orbit) in &mut query {
        let position = orbit.target
            + Vec3::new(t.sin() * orbit.radius, orbit.height, t.cos() * orbit.radius);
        transform.translation = position;
        transform.look_at(orbit.target, Vec3::Y);
    }
}
