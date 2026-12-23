/* SPDX-FileCopyrightText: 2020 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edsculpt
 */

#include "MEM_guardedalloc.h"

#include "BLI_array_utils.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

#include "BKE_attribute.hh"
#include "BKE_brush.hh"
#include "BKE_context.hh"
#include "BKE_kelvinlet.h"
#include "BKE_layer.hh"
#include "BKE_mesh.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_paint_bvh.hh"
#include "BKE_paint_types.hh"
#include "BKE_subdiv_ccg.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "ED_screen.hh"
#include "ED_sculpt.hh"
#include "ED_view3d.hh"

#include "../paint_intern.hh"
#include "mesh_brush_common.hh"
#include "paint_mask.hh"
#include "sculpt_filter.hh"
#include "sculpt_intern.hh"
#include "sculpt_undo.hh"

#include "BLT_translation.hh"

#include "RNA_access.hh"
#include "RNA_define.hh"

#include "bmesh.hh"

#include <cmath>
#include <cstdlib>

namespace blender::ed::sculpt_paint {

float3x3 orthonormalize_basis(const float3x3 &raw, bool *r_is_negative)
{
  float3 c0 = math::normalize(raw[0]);
  if (math::is_zero(c0)) {
    c0 = float3(1.0f, 0.0f, 0.0f);
  }
  float3 c1 = math::normalize(raw[1] - c0 * math::dot(c0, raw[1]));
  if (math::is_zero(c1)) {
    const float3 fallback = (std::abs(c0.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                      float3(0.0f, 1.0f, 0.0f);
    c1 = math::normalize(math::cross(c0, fallback));
  }
  const float3 c2 = math::cross(c0, c1);
  if (r_is_negative != nullptr) {
    *r_is_negative = math::dot(c2, raw[2]) < 0.0f;
  }
  return float3x3(c0, c1, c2);
}

static void finish_pivot_change(bContext *C, Object &ob)
{
  const Mesh &mesh = *id_cast<const Mesh *>(ob.data);
  ARegion *region = CTX_wm_region(C);

  Paint *paint = BKE_paint_get_active_from_context(C);
  bke::paint::stroke_set_location(*paint, bke::paint::pivot_pos_get(mesh));

  ED_region_tag_redraw(region);
  WM_event_add_notifier(C, NC_GEOM | ND_SELECT, ob.data);
}

void transform_begin(bContext *C, Object &ob, const float2 &mval, const char *undo_name)
{
  const Scene &scene = *CTX_data_scene(C);
  ToolSettings &ts = *CTX_data_tool_settings(C);
  Sculpt &sd = *(ts.sculpt);
  SculptSession &ss = *ob.runtime->sculpt_session;
  Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(C);

  BKE_sculptsession_update_for_edit(depsgraph, &ob, false);
  undo::push_begin_ex(scene, ob, undo_name);

  vert_random_access_ensure(ob);

  const float mval_fl[2] = {mval.x, mval.y};
  filter::cache_init(C, ob, sd, undo::Type::Position, mval_fl, 5.0, 1.0f);

  if (sd.transform_mode == SCULPT_TRANSFORM_MODE_RADIUS_ELASTIC) {
    ss.filter_cache->transform_displacement_mode = TransformDisplacementMode::Incremental;
  }
  else {
    ss.filter_cache->transform_displacement_mode = TransformDisplacementMode::Original;
  }
}

void transform_finish_pivot_only(bContext *C,
                                 Object &ob,
                                 const float3 &init_pivot_pos,
                                 const math::Quaternion &init_pivot_rot,
                                 const char *undo_name,
                                 const bool force_undo)
{
  const Mesh &mesh = *id_cast<const Mesh *>(ob.data);
  const float3 curr_pivot_pos = bke::paint::pivot_pos_get(mesh);
  const math::Quaternion curr_pivot_rot = bke::paint::pivot_rot_get(mesh);
  if (force_undo || curr_pivot_pos != init_pivot_pos ||
      float4(curr_pivot_rot) != float4(init_pivot_rot))
  {
    const char *step_name = (undo_name != nullptr && undo_name[0] != '\0') ? undo_name :
                                                                             "Transform Pivot";
    undo::push_pivot_from_init(ob, step_name, init_pivot_pos, init_pivot_rot);
  }
  finish_pivot_change(C, ob);
}

static float4x4 conjugate_by_reflection(const float4x4 &mat,
                                        const bool flip_x,
                                        const bool flip_y,
                                        const bool flip_z)
{
  if (!flip_x && !flip_y && !flip_z) {
    return mat;
  }
  const float4 s(flip_x ? -1.0f : 1.0f, flip_y ? -1.0f : 1.0f, flip_z ? -1.0f : 1.0f, 1.0f);
  float4x4 res;
  for (int col = 0; col < 4; col++) {
    res[col] = mat[col] * s * s[col];
  }
  return res;
}

static std::array<float4x4, 8> transform_matrices_from_delta(const float4x4 &primary_delta,
                                                             const float3 &ref_pivot_pos,
                                                             const ePaintSymmetryFlags symm)
{
  std::array<float4x4, 8> mats;
  for (int i = 0; i < PAINT_SYMM_AREAS; i++) {
    const bool flip_x = flag_is_set(symm, PAINT_SYMM_X) &&
                        (((i & PAINT_SYMM_AREA_X) != 0) != (ref_pivot_pos.x < 0.0f));
    const bool flip_y = flag_is_set(symm, PAINT_SYMM_Y) &&
                        (((i & PAINT_SYMM_AREA_Y) != 0) != (ref_pivot_pos.y < 0.0f));
    const bool flip_z = flag_is_set(symm, PAINT_SYMM_Z) &&
                        (((i & PAINT_SYMM_AREA_Z) != 0) != (ref_pivot_pos.z < 0.0f));
    mats[i] = conjugate_by_reflection(primary_delta, flip_x, flip_y, flip_z);
  }
  return mats;
}

static constexpr float transform_mirror_max_distance_eps = 0.00002f;

struct TransformLocalData {
  Vector<float3> positions;
  Vector<float> factors;
  Vector<float3> translations;
};

BLI_NOINLINE static void calc_symm_area_transform_translations(
    const Span<float3> positions,
    const std::array<float4x4, 8> &transform_mats,
    const MutableSpan<float3> translations)
{
  for (const int i : positions.index_range()) {
    const ePaintSymmetryAreas symm_area = get_vertex_symm_area(positions[i]);
    const float3 transformed = math::transform_point(transform_mats[symm_area], positions[i]);
    translations[i] = transformed - positions[i];
  }
}

BLI_NOINLINE static void filter_translations_with_symmetry(const Span<float3> positions,
                                                           const ePaintSymmetryFlags symm,
                                                           const MutableSpan<float3> translations)
{
  if (!flag_is_set(symm, PAINT_SYMM_AXIS_ALL)) {
    return;
  }
  for (const int i : positions.index_range()) {
    if (flag_is_set(symm, PAINT_SYMM_X) &&
        (std::abs(positions[i].x) < transform_mirror_max_distance_eps))
    {
      translations[i].x = 0.0f;
    }
    if (flag_is_set(symm, PAINT_SYMM_Y) &&
        (std::abs(positions[i].y) < transform_mirror_max_distance_eps))
    {
      translations[i].y = 0.0f;
    }
    if (flag_is_set(symm, PAINT_SYMM_Z) &&
        (std::abs(positions[i].z) < transform_mirror_max_distance_eps))
    {
      translations[i].z = 0.0f;
    }
  }
}

static void transform_node_mesh(const Sculpt &sd,
                                const std::array<float4x4, 8> &transform_mats,
                                const MeshAttributeData &attribute_data,
                                const bke::pbvh::MeshNode &node,
                                Object &object,
                                TransformLocalData &tls,
                                const PositionDeformData &position_data)
{
  SculptSession &ss = *object.runtime->sculpt_session;

  const Span<int> verts = node.verts();
  const OrigPositionData orig_data = orig_position_data_get_mesh(object, node);

  tls.factors.resize(verts.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(attribute_data.hide_vert, attribute_data.mask, verts, factors);

  tls.translations.resize(verts.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_symm_area_transform_translations(orig_data.positions, transform_mats, translations);
  scale_translations(translations, factors);

  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(object);
  filter_translations_with_symmetry(orig_data.positions, symm, translations);

  clip_and_lock_translations(sd, ss, position_data.eval, verts, translations);
  position_data.deform(translations, verts);
}

static void transform_node_multires(const Sculpt &sd,
                                    Multiresolution &multires,
                                    const std::array<float4x4, 8> &transform_mats,
                                    const bke::pbvh::MultiresNode &node,
                                    Object &object,
                                    TransformLocalData &tls,
                                    const MultiresDeformData &deform_data)
{
  SculptSession &ss = *object.runtime->sculpt_session;
  const int grid_size = multires.grid_size();

  const OrigPositionData orig_data = orig_position_data_get_multires(object, node);
  const Span<float3> positions = deform_data.positions.slice(node.range(grid_size));

  tls.factors.resize(positions.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(
      multires.hidden_verts(), multires.masks(), node.range(grid_size), factors);

  tls.translations.resize(positions.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_symm_area_transform_translations(orig_data.positions, transform_mats, translations);

  scale_translations(translations, factors);

  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(object);
  filter_translations_with_symmetry(orig_data.positions, symm, translations);

  clip_and_lock_translations(sd, ss, orig_data.positions, translations);
  deform_data.deform(node.range(grid_size), translations);
}

static void transform_node_grids(const Sculpt &sd,
                                 const std::array<float4x4, 8> &transform_mats,
                                 const bke::pbvh::GridsNode &node,
                                 Object &object,
                                 TransformLocalData &tls)
{
  SculptSession &ss = *object.runtime->sculpt_session;
  SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
  const CCGKey key = BKE_subdiv_ccg_key_top_level(subdiv_ccg);

  const Span<int> grids = node.grids();
  const int grid_verts_num = grids.size() * key.grid_area;

  const OrigPositionData orig_data = orig_position_data_get_grids(object, node);

  tls.factors.resize(grid_verts_num);
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(subdiv_ccg, grids, factors);

  tls.translations.resize(grid_verts_num);
  const MutableSpan<float3> translations = tls.translations;
  calc_symm_area_transform_translations(orig_data.positions, transform_mats, translations);

  scale_translations(translations, factors);

  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(object);
  filter_translations_with_symmetry(orig_data.positions, symm, translations);

  clip_and_lock_translations(sd, ss, orig_data.positions, translations);
  apply_translations(translations, grids, subdiv_ccg);
}

static void transform_node_bmesh(const Sculpt &sd,
                                 const std::array<float4x4, 8> &transform_mats,
                                 bke::pbvh::BMeshNode &node,
                                 Object &object,
                                 TransformLocalData &tls)
{
  SculptSession &ss = *object.runtime->sculpt_session;

  const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&node);

  Array<float3> orig_positions(verts.size());
  Array<float3> orig_normals(verts.size());
  orig_position_data_gather_bmesh(*ss.bm_log, verts, orig_positions, orig_normals);

  tls.factors.resize(verts.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(*ss.bm, verts, factors);

  tls.translations.resize(verts.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_symm_area_transform_translations(orig_positions, transform_mats, translations);

  scale_translations(translations, factors);

  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(object);
  filter_translations_with_symmetry(orig_positions, symm, translations);

  clip_and_lock_translations(sd, ss, orig_positions, translations);
  apply_translations(translations, verts);
}

static void sculpt_transform_all_vertices_mats(const Depsgraph &depsgraph,
                                               const Sculpt &sd,
                                               Object &ob,
                                               const std::array<float4x4, 8> &transform_mats)
{
  undo::restore_position_from_undo_step(depsgraph, ob);

  SculptSession &ss = *ob.runtime->sculpt_session;

  /* Regular transform applies all symmetry passes at once as it is split by symmetry areas
   * (each vertex can only be transformed once by the transform matrix of its area). */
  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(ob);
  Mesh &mesh = *id_cast<Mesh *>(ob.data);
  const IndexMask &node_mask = ss.filter_cache->node_mask;

  threading::EnumerableThreadSpecific<TransformLocalData> all_tls;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const MeshAttributeData attribute_data(mesh);
      MutableSpan<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      const PositionDeformData position_data(depsgraph, ob);
      node_mask.foreach_index(
          [&](const int i) {
            TransformLocalData &tls = all_tls.local();
            transform_node_mesh(
                sd, transform_mats, attribute_data, nodes[i], ob, tls, position_data);
            bke::pbvh::update_node_bounds_mesh(position_data.eval, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::Multires: {
      Multiresolution &multires = *mesh.multires;
      MutableSpan<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
      const MultiresDeformData deform_data(mesh);
      node_mask.foreach_index(
          [&](const int i) {
            TransformLocalData &tls = all_tls.local();
            transform_node_multires(sd, multires, transform_mats, nodes[i], ob, tls, deform_data);
            bke::pbvh::update_node_bounds_multires(
                multires.grid_size(), multires.positions(), pbvh.offsets, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::Grids: {
      SubdivCCG &subdiv_ccg = *ob.runtime->sculpt_session->subdiv_ccg;
      MutableSpan<float3> positions = subdiv_ccg.positions;
      MutableSpan<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      node_mask.foreach_index(
          [&](const int i) {
            TransformLocalData &tls = all_tls.local();
            transform_node_grids(sd, transform_mats, nodes[i], ob, tls);
            bke::pbvh::update_node_bounds_grids(subdiv_ccg.grid_area, positions, nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
    case bke::pbvh::Type::BMesh: {
      MutableSpan<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      node_mask.foreach_index(
          [&](const int i) {
            TransformLocalData &tls = all_tls.local();
            transform_node_bmesh(sd, transform_mats, nodes[i], ob, tls);
            bke::pbvh::update_node_bounds_bmesh(nodes[i]);
          },
          exec_mode::grain_size(1));
      break;
    }
  }
  pbvh.tag_positions_changed(node_mask);
  pbvh.flush_bounds_to_parents();
}

BLI_NOINLINE static void calc_transform_translations(const float4x4 &elastic_transform_mat,
                                                     const Span<float3> positions,
                                                     const MutableSpan<float3> r_translations)
{
  for (const int i : positions.index_range()) {
    const float3 transformed = math::transform_point(elastic_transform_mat, positions[i]);
    r_translations[i] = transformed - positions[i];
  }
}

BLI_NOINLINE static void apply_kelvinet_to_translations(const KelvinletParams &params,
                                                        const float3 &elastic_transform_pivot,
                                                        const Span<float3> positions,
                                                        const MutableSpan<float3> translations)
{
  for (const int i : positions.index_range()) {
    BKE_kelvinlet_grab_triscale(
        translations[i], &params, positions[i], elastic_transform_pivot, translations[i]);
  }
}

static void elastic_transform_node_mesh(const Sculpt &sd,
                                        const KelvinletParams &params,
                                        const float4x4 &elastic_transform_mat,
                                        const float3 &elastic_transform_pivot,
                                        const MeshAttributeData &attribute_data,
                                        const bke::pbvh::MeshNode &node,
                                        Object &object,
                                        TransformLocalData &tls,
                                        const PositionDeformData &position_data)
{
  const SculptSession &ss = *object.runtime->sculpt_session;

  const Span<int> verts = node.verts();
  const MutableSpan positions = gather_data_mesh(position_data.eval, verts, tls.positions);

  /* TODO: Using the factors array is unnecessary when there are no hidden vertices and no mask. */
  tls.factors.resize(verts.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(attribute_data.hide_vert, attribute_data.mask, verts, factors);
  scale_factors(factors, 20.0f);

  tls.translations.resize(verts.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_transform_translations(elastic_transform_mat, positions, translations);
  apply_kelvinet_to_translations(params, elastic_transform_pivot, positions, translations);

  scale_translations(translations, factors);

  clip_and_lock_translations(sd, ss, position_data.eval, verts, translations);
  position_data.deform(translations, verts);
}

static void elastic_transform_node_multires(const Sculpt &sd,
                                            const KelvinletParams &params,
                                            const float4x4 &elastic_transform_mat,
                                            const float3 &elastic_transform_pivot,
                                            const bke::pbvh::MultiresNode &node,
                                            Multiresolution &multires,
                                            Object &object,
                                            TransformLocalData &tls,
                                            const MultiresDeformData &deform_data)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  const int grid_size = multires.grid_size();
  const Span<float3> positions = deform_data.positions.slice(node.range(grid_size));

  tls.factors.resize(positions.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(
      multires.hidden_verts(), multires.masks(), node.range(grid_size), factors);
  scale_factors(factors, 20.0f);

  tls.translations.resize(positions.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_transform_translations(elastic_transform_mat, positions, translations);
  apply_kelvinet_to_translations(params, elastic_transform_pivot, positions, translations);

  scale_translations(translations, factors);

  clip_and_lock_translations(sd, ss, positions, translations);
  deform_data.deform(node.range(grid_size), translations);
}

static void elastic_transform_node_grids(const Sculpt &sd,
                                         const KelvinletParams &params,
                                         const float4x4 &elastic_transform_mat,
                                         const float3 &elastic_transform_pivot,
                                         const bke::pbvh::GridsNode &node,
                                         Object &object,
                                         TransformLocalData &tls)
{
  SculptSession &ss = *object.runtime->sculpt_session;
  SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;

  const Span<int> grids = node.grids();
  const MutableSpan positions = gather_grids_positions(subdiv_ccg, grids, tls.positions);

  /* TODO: Using the factors array is unnecessary when there are no hidden vertices and no mask. */
  tls.factors.resize(positions.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(subdiv_ccg, grids, factors);
  scale_factors(factors, 20.0f);

  tls.translations.resize(positions.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_transform_translations(elastic_transform_mat, positions, translations);
  apply_kelvinet_to_translations(params, elastic_transform_pivot, positions, translations);

  scale_translations(translations, factors);

  clip_and_lock_translations(sd, ss, positions, translations);
  apply_translations(translations, grids, subdiv_ccg);
}

static void elastic_transform_node_bmesh(const Sculpt &sd,
                                         const KelvinletParams &params,
                                         const float4x4 &elastic_transform_mat,
                                         const float3 &elastic_transform_pivot,
                                         bke::pbvh::BMeshNode &node,
                                         Object &object,
                                         TransformLocalData &tls)
{
  SculptSession &ss = *object.runtime->sculpt_session;

  const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(&node);
  const MutableSpan positions = gather_bmesh_positions(verts, tls.positions);

  tls.factors.resize(verts.size());
  const MutableSpan<float> factors = tls.factors;
  fill_factor_from_hide_and_mask(*ss.bm, verts, factors);
  scale_factors(factors, 20.0f);

  tls.translations.resize(verts.size());
  const MutableSpan<float3> translations = tls.translations;
  calc_transform_translations(elastic_transform_mat, positions, translations);
  apply_kelvinet_to_translations(params, elastic_transform_pivot, positions, translations);

  scale_translations(translations, factors);

  clip_and_lock_translations(sd, ss, positions, translations);
  apply_translations(translations, verts);
}

static void transform_radius_elastic_pass(const Depsgraph &depsgraph,
                                          const Sculpt &sd,
                                          Object &ob,
                                          const float transform_radius,
                                          const float3 &pivot_pos,
                                          const float4x4 &step_delta)
{
  SculptSession &ss = *ob.runtime->sculpt_session;
  BLI_assert(ss.filter_cache->transform_displacement_mode ==
             TransformDisplacementMode::Incremental);

  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(ob);

  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(ob);
  const IndexMask &node_mask = ss.filter_cache->node_mask;
  Mesh &mesh = *id_cast<Mesh *>(ob.data);

  KelvinletParams params;
  /* TODO(pablodp606): These parameters can be exposed if needed as transform strength and volume
   * preservation like in the elastic deform brushes. Setting them to the same default as elastic
   * deform triscale grab because they work well in most cases. */
  const float force = 1.0f;
  const float shear_modulus = 1.0f;
  const float poisson_ratio = 0.4f;
  BKE_kelvinlet_init_params(&params, transform_radius, force, shear_modulus, poisson_ratio);

  threading::EnumerableThreadSpecific<TransformLocalData> all_tls;
  const MultiresDeformData elastic_deform_data(mesh);
  for (ePaintSymmetryFlags symmpass = PAINT_SYMM_NONE; symmpass <= symm; symmpass++) {
    if (!is_symmetry_iteration_valid(symmpass, symm)) {
      continue;
    }

    const float3 elastic_transform_pivot = symmetry_flip(pivot_pos, symmpass);

    const float4x4 elastic_transform_mat = conjugate_by_reflection(
        step_delta,
        flag_is_set(symmpass, PAINT_SYMM_X),
        flag_is_set(symmpass, PAINT_SYMM_Y),
        flag_is_set(symmpass, PAINT_SYMM_Z));
    switch (pbvh.type()) {
      case bke::pbvh::Type::Mesh: {
        MutableSpan<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
        const PositionDeformData position_data(depsgraph, ob);
        const MeshAttributeData attribute_data(mesh);
        node_mask.foreach_index(
            [&](const int i) {
              TransformLocalData &tls = all_tls.local();
              elastic_transform_node_mesh(sd,
                                          params,
                                          elastic_transform_mat,
                                          elastic_transform_pivot,
                                          attribute_data,
                                          nodes[i],
                                          ob,
                                          tls,
                                          position_data);
              bke::pbvh::update_node_bounds_mesh(position_data.eval, nodes[i]);
            },
            exec_mode::grain_size(1));
        break;
      }
      case bke::pbvh::Type::Multires: {
        Multiresolution &multires = *mesh.multires;
        MutableSpan<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
        node_mask.foreach_index(
            [&](const int i) {
              TransformLocalData &tls = all_tls.local();
              elastic_transform_node_multires(sd,
                                              params,
                                              elastic_transform_mat,
                                              elastic_transform_pivot,
                                              nodes[i],
                                              multires,
                                              ob,
                                              tls,
                                              elastic_deform_data);
              bke::pbvh::update_node_bounds_multires(
                  multires.grid_size(), multires.positions(), pbvh.offsets, nodes[i]);
            },
            exec_mode::grain_size(1));
        break;
      }
      case bke::pbvh::Type::Grids: {
        SubdivCCG &subdiv_ccg = *ob.runtime->sculpt_session->subdiv_ccg;
        MutableSpan<float3> positions = subdiv_ccg.positions;
        MutableSpan<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
        node_mask.foreach_index(
            [&](const int i) {
              TransformLocalData &tls = all_tls.local();
              elastic_transform_node_grids(
                  sd, params, elastic_transform_mat, elastic_transform_pivot, nodes[i], ob, tls);
              bke::pbvh::update_node_bounds_grids(subdiv_ccg.grid_area, positions, nodes[i]);
            },
            exec_mode::grain_size(1));
        break;
      }
      case bke::pbvh::Type::BMesh: {
        MutableSpan<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
        node_mask.foreach_index(
            [&](const int i) {
              TransformLocalData &tls = all_tls.local();
              elastic_transform_node_bmesh(
                  sd, params, elastic_transform_mat, elastic_transform_pivot, nodes[i], ob, tls);
              bke::pbvh::update_node_bounds_bmesh(nodes[i]);
            },
            exec_mode::grain_size(1));
        break;
      }
    }
  }
  pbvh.tag_positions_changed(node_mask);
  pbvh.flush_bounds_to_parents();
}

static float calc_elastic_transform_radius(bContext *C,
                                           Depsgraph *depsgraph,
                                           const Sculpt &sd,
                                           const float3 &init_pivot_pos)
{
  const Brush &brush = *BKE_paint_brush_for_read(&sd.paint);
  if (BKE_brush_use_locked_size(&sd.paint, &brush)) {
    return BKE_brush_unprojected_radius_get(&sd.paint, &brush);
  }
  ViewContext vc = ED_view3d_viewcontext_init(C, depsgraph);
  return paint_calc_object_space_radius(
      vc, init_pivot_pos, BKE_brush_radius_get(&sd.paint, &brush));
}

void transform_update_from_delta(bContext *C,
                                 Object &ob,
                                 const float4x4 &total_delta,
                                 const float4x4 &step_delta,
                                 const float3 &init_pivot_pos,
                                 const float3 &curr_pivot_pos)
{
  ToolSettings &ts = *CTX_data_tool_settings(C);
  Sculpt &sd = *(ts.sculpt);
  Depsgraph *depsgraph = CTX_data_depsgraph_pointer(C);

  vert_random_access_ensure(ob);
  BKE_sculptsession_update_for_edit(depsgraph, &ob, false);

  switch (sd.transform_mode) {
    case SCULPT_TRANSFORM_MODE_ALL_VERTICES: {
      const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(ob);
      const std::array<float4x4, 8> transform_mats = transform_matrices_from_delta(
          total_delta, init_pivot_pos, symm);
      sculpt_transform_all_vertices_mats(*depsgraph, sd, ob, transform_mats);
      break;
    }
    case SCULPT_TRANSFORM_MODE_RADIUS_ELASTIC: {
      const float transform_radius = calc_elastic_transform_radius(
          C, depsgraph, sd, init_pivot_pos);
      transform_radius_elastic_pass(
          *depsgraph, sd, ob, transform_radius, curr_pivot_pos, step_delta);
      break;
    }
  }

  flush_update_step(C, UpdateType::Position);
}

void transform_cancel(bContext *C, Object &ob)
{
  SculptSession &ss = *ob.runtime->sculpt_session;
  /* Canceling "Elastic" transforms (due to its #TransformDisplacementMode::Incremental nature),
   * requires restoring positions from undo. For "All Vertices" there is no benefit in using the
   * transform system to update to original positions either. */
  Depsgraph &depsgraph = *CTX_data_depsgraph_pointer(C);
  undo::restore_position_from_undo_step(depsgraph, ob);

  bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(ob);
  bke::pbvh::update_normals(depsgraph, ob, pbvh);
  pbvh.update_bounds(depsgraph, ob);

  MEM_delete(ss.filter_cache);
  ss.filter_cache = nullptr;
  undo::push_cancel();
  flush_update_done(C, ob, UpdateType::Position);
}

void transform_end(bContext *C, Object &ob)
{
  SculptSession &ss = *ob.runtime->sculpt_session;
  const Mesh &mesh = *id_cast<const Mesh *>(ob.data);
  MEM_delete(ss.filter_cache);
  ss.filter_cache = nullptr;
  undo::push_end(ob);
  if (Paint *paint = BKE_paint_get_active_from_context(C)) {
    bke::paint::stroke_set_location(*paint, bke::paint::pivot_pos_get(mesh));
  }
  flush_update_done(C, ob, UpdateType::Position);
}

enum class PivotPositionMode {
  Origin = 0,
  Unmasked = 1,
  MaskBorder = 2,
  ActiveVert = 3,
  CursorSurface = 4,
};

static EnumPropertyItem prop_sculpt_pivot_position_types[] = {
    {int(PivotPositionMode::Origin),
     "ORIGIN",
     0,
     "Origin",
     "Sets the pivot to the origin of the sculpt"},
    {int(PivotPositionMode::Unmasked),
     "UNMASKED",
     0,
     "Unmasked",
     "Sets the pivot position to the average position of the unmasked vertices"},
    {int(PivotPositionMode::MaskBorder),
     "BORDER",
     0,
     "Mask Border",
     "Sets the pivot position to the center of the border of the mask"},
    {int(PivotPositionMode::ActiveVert),
     "ACTIVE",
     0,
     "Active Vertex",
     "Sets the pivot position to the active vertex position"},
    {int(PivotPositionMode::CursorSurface),
     "SURFACE",
     0,
     "Surface",
     "Sets the pivot position to the surface under the cursor"},
    {0, nullptr, 0, nullptr, nullptr},
};

static bool set_pivot_depends_on_cursor(bContext & /*C*/, wmOperatorType & /*ot*/, PointerRNA *ptr)
{
  if (!ptr) {
    return true;
  }
  const PivotPositionMode mode = RNA_enum_get<PivotPositionMode>(ptr, "mode");
  return ELEM(mode, PivotPositionMode::CursorSurface, PivotPositionMode::ActiveVert);
}

struct AveragePositionAccumulation {
  double3 position;
  double weight_total;
};

static AveragePositionAccumulation combine_average_position_accumulation(
    const AveragePositionAccumulation &a, const AveragePositionAccumulation &b)
{
  return AveragePositionAccumulation{a.position + b.position, a.weight_total + b.weight_total};
}

BLI_NOINLINE static void accumulate_weighted_average_position(const Span<float3> positions,
                                                              const Span<float> factors,
                                                              AveragePositionAccumulation &total)
{
  BLI_assert(positions.size() == factors.size());

  for (const int i : positions.index_range()) {
    total.position += double3(positions[i] * factors[i]);
    total.weight_total += factors[i];
  }
}

static float3 average_unmasked_position(const Depsgraph &depsgraph,
                                        const Object &object,
                                        const float3 &pivot,
                                        const ePaintSymmetryFlags symm)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Mesh &mesh = *id_cast<const Mesh *>(object.data);

  IndexMaskMemory memory;
  const IndexMask node_mask = bke::pbvh::search_nodes(
      pbvh, memory, [&](const bke::pbvh::Node &node) {
        return !node_fully_masked_or_hidden(node);
      });

  struct LocalData {
    Vector<float> factors;
    Vector<float3> positions;
  };

  threading::EnumerableThreadSpecific<LocalData> all_tls;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const Span<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      const MeshAttributeData attribute_data(mesh);
      const Span<float3> vert_positions = bke::pbvh::vert_positions_eval(depsgraph, object);
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            threading::isolate_task([&]() {
              node_mask.slice(range).foreach_index([&](const int i) {
                const Span<int> verts = nodes[i].verts();

                tls.positions.resize(verts.size());
                const MutableSpan<float3> positions = tls.positions;
                array_utils::gather(vert_positions, verts, positions);

                tls.factors.resize(verts.size());
                const MutableSpan<float> factors = tls.factors;
                fill_factor_from_hide_and_mask(
                    attribute_data.hide_vert, attribute_data.mask, verts, factors);
                filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

                accumulate_weighted_average_position(positions, factors, sum);
              });
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::Multires: {
      const Span<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
      Multiresolution &multires = *mesh.multires;
      const int grid_size = multires.grid_size();
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<float3> positions = multires.positions().slice(nodes[i].range(grid_size));

              tls.factors.resize(positions.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide_and_mask(
                  multires.hidden_verts(), multires.masks(), nodes[i].range(grid_size), factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::Grids: {
      const Span<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      const SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<int> grids = nodes[i].grids();
              const MutableSpan positions = gather_grids_positions(
                  subdiv_ccg, grids, tls.positions);

              tls.factors.resize(positions.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide_and_mask(subdiv_ccg, grids, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::BMesh: {
      const Span<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(
                  &const_cast<bke::pbvh::BMeshNode &>(nodes[i]));
              const MutableSpan positions = gather_bmesh_positions(verts, tls.positions);

              tls.factors.resize(verts.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide_and_mask(*ss.bm, verts, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
  }
  BLI_assert_unreachable();
  return float3(0);
}

BLI_NOINLINE static void mask_border_weight_calc(const Span<float> masks,
                                                 const MutableSpan<float> factors)
{
  constexpr float threshold = 0.2f;

  for (const int i : masks.index_range()) {
    if (std::abs(masks[i] - 0.5f) > threshold) {
      factors[i] = 0.0f;
    }
  }
};

static float3 average_mask_border_position(const Depsgraph &depsgraph,
                                           const Object &object,
                                           const float3 &pivot,
                                           const ePaintSymmetryFlags symm)
{
  const SculptSession &ss = *object.runtime->sculpt_session;
  const bke::pbvh::Tree &pbvh = *bke::object::pbvh_get(object);
  const Mesh &mesh = *id_cast<const Mesh *>(object.data);

  IndexMaskMemory memory;
  const IndexMask node_mask = bke::pbvh::search_nodes(
      pbvh, memory, [&](const bke::pbvh::Node &node) {
        return !node_fully_masked_or_hidden(node);
      });

  struct LocalData {
    Vector<float> factors;
    Vector<float> masks;
    Vector<float3> positions;
  };

  threading::EnumerableThreadSpecific<LocalData> all_tls;
  switch (pbvh.type()) {
    case bke::pbvh::Type::Mesh: {
      const Span<bke::pbvh::MeshNode> nodes = pbvh.nodes<bke::pbvh::MeshNode>();
      const Span<float3> vert_positions = bke::pbvh::vert_positions_eval(depsgraph, object);
      const bke::AttributeAccessor attributes = mesh.attributes();
      const VArraySpan mask_attr = *attributes.lookup_or_default<float>(
          ".sculpt_mask", bke::AttrDomain::Point, 0.0f);
      const VArraySpan hide_vert = *attributes.lookup<bool>(".hide_vert", bke::AttrDomain::Point);
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<int> verts = nodes[i].verts();
              MutableSpan positions = gather_data_mesh(vert_positions, verts, tls.positions);
              MutableSpan masks = gather_data_mesh(mask_attr, verts, tls.masks);

              tls.factors.resize(verts.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide(hide_vert, verts, factors);

              mask_border_weight_calc(masks, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::Multires: {
      const Span<bke::pbvh::MultiresNode> nodes = pbvh.nodes<bke::pbvh::MultiresNode>();
      Multiresolution &multires = *mesh.multires;

      if (multires.masks().is_empty()) {
        return float3(0.0f);
      }

      const int grid_size = multires.grid_size();

      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<float3> positions = multires.positions().slice(nodes[i].range(grid_size));
              const Span<float> masks = multires.masks().slice(nodes[i].range(grid_size));

              tls.factors.resize(positions.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide(multires.hidden_verts(), nodes[i].range(grid_size), factors);
              mask_border_weight_calc(masks, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::Grids: {
      const Span<bke::pbvh::GridsNode> nodes = pbvh.nodes<bke::pbvh::GridsNode>();
      const SubdivCCG &subdiv_ccg = *ss.subdiv_ccg;
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Span<int> grids = nodes[i].grids();
              const MutableSpan positions = gather_grids_positions(
                  subdiv_ccg, grids, tls.positions);

              tls.masks.resize(positions.size());
              const MutableSpan<float> masks = tls.masks;
              mask::gather_mask_grids(subdiv_ccg, grids, masks);

              tls.factors.resize(positions.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide(subdiv_ccg, grids, factors);
              mask_border_weight_calc(masks, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
    case bke::pbvh::Type::BMesh: {
      const Span<bke::pbvh::BMeshNode> nodes = pbvh.nodes<bke::pbvh::BMeshNode>();
      const AveragePositionAccumulation total = threading::parallel_reduce(
          node_mask.index_range(),
          1,
          AveragePositionAccumulation{},
          [&](const IndexRange range, AveragePositionAccumulation sum) {
            LocalData &tls = all_tls.local();
            node_mask.slice(range).foreach_index([&](const int i) {
              const Set<BMVert *, 0> &verts = BKE_pbvh_bmesh_node_unique_verts(
                  &const_cast<bke::pbvh::BMeshNode &>(nodes[i]));
              const MutableSpan positions = gather_bmesh_positions(verts, tls.positions);

              tls.masks.resize(verts.size());
              const MutableSpan<float> masks = tls.masks;
              mask::gather_mask_bmesh(*ss.bm, verts, masks);

              tls.factors.resize(verts.size());
              const MutableSpan<float> factors = tls.factors;
              fill_factor_from_hide(verts, factors);
              mask_border_weight_calc(masks, factors);
              filter_verts_outside_symmetry_area(positions, pivot, symm, factors);

              accumulate_weighted_average_position(positions, factors, sum);
            });
            return sum;
          },
          combine_average_position_accumulation);
      return float3(math::safe_divide(total.position, total.weight_total));
    }
  }
  BLI_assert_unreachable();
  return float3(0);
}

static wmOperatorStatus set_pivot_position_exec(bContext *C, wmOperator *op)
{
  Object &ob = *CTX_data_active_object(C);
  SculptSession &ss = *ob.runtime->sculpt_session;
  Mesh &mesh = *id_cast<Mesh *>(ob.data);
  Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(C);
  const ePaintSymmetryFlags symm = mesh_symmetry_xyz_get(ob);

  const PivotPositionMode mode = RNA_enum_get<PivotPositionMode>(op->ptr, "mode");

  const View3D *v3d = CTX_wm_view3d(C);
  const Base *base = CTX_data_active_base(C);
  if (!BKE_base_is_visible(v3d, base)) {
    return OPERATOR_CANCELLED;
  }

  BKE_sculptsession_update_for_edit(depsgraph, &ob, false);

  const float3 init_pivot_pos = bke::paint::pivot_pos_get(mesh);
  const math::Quaternion init_pivot_rot = bke::paint::pivot_rot_get(mesh);
  float3 pivot_pos = init_pivot_pos;
  switch (mode) {
    case PivotPositionMode::Origin:
      pivot_pos = float3(0.0f);
      break;
    case PivotPositionMode::Unmasked:
      pivot_pos = average_unmasked_position(*depsgraph, ob, pivot_pos, symm);
      break;
    case PivotPositionMode::MaskBorder:
      pivot_pos = average_mask_border_position(*depsgraph, ob, pivot_pos, symm);
      break;
    case PivotPositionMode::ActiveVert: {
      const float2 mval(RNA_float_get(op->ptr, "mouse_x"), RNA_float_get(op->ptr, "mouse_y"));
      if (cursor_geometry_info_update(C, mval, false)) {
        pivot_pos = ss.active_vert_position(*depsgraph, ob);
      }
      break;
    }
    case PivotPositionMode::CursorSurface: {
      const float2 mval(RNA_float_get(op->ptr, "mouse_x"), RNA_float_get(op->ptr, "mouse_y"));
      if (std::optional<float3> stroke_location = stroke_get_location_bvh(C, mval, false)) {
        pivot_pos = *stroke_location;
      }
      break;
    }
  }

  bke::paint::pivot_pos_set(mesh, pivot_pos);
  transform_finish_pivot_only(
      C, ob, init_pivot_pos, init_pivot_rot, op->type->name, /*force_undo=*/true);

  return OPERATOR_FINISHED;
}

static wmOperatorStatus set_pivot_position_invoke(bContext *C,
                                                  wmOperator *op,
                                                  const wmEvent *event)
{
  RNA_float_set(op->ptr, "mouse_x", event->mval[0]);
  RNA_float_set(op->ptr, "mouse_y", event->mval[1]);
  return set_pivot_position_exec(C, op);
}

static bool set_pivot_position_poll_property(const bContext * /*C*/,
                                             wmOperator *op,
                                             const PropertyRNA *prop)
{
  if (STRPREFIX(RNA_property_identifier(prop), "mouse_")) {
    const PivotPositionMode mode = RNA_enum_get<PivotPositionMode>(op->ptr, "mode");
    return ELEM(mode, PivotPositionMode::CursorSurface, PivotPositionMode::ActiveVert);
  }
  return true;
}

static std::string enum_mode_description(const EnumPropertyItem *items, PointerRNA *ptr)
{
  const char *description = "";
  if (RNA_enum_description(items, RNA_enum_get(ptr, "mode"), &description) && description) {
    return TIP_(description);
  }
  return "";
}

static std::string set_pivot_position_get_description(bContext * /*C*/,
                                                      wmOperatorType * /*ot*/,
                                                      PointerRNA *ptr)
{
  return enum_mode_description(prop_sculpt_pivot_position_types, ptr);
}

void SCULPT_OT_set_pivot_position(wmOperatorType *ot)
{
  ot->name = "Set Pivot Position";
  ot->idname = "SCULPT_OT_set_pivot_position";
  ot->description = "Sets the sculpt transform pivot position";

  ot->invoke = set_pivot_position_invoke;
  ot->exec = set_pivot_position_exec;
  ot->poll = sculpt_mode_poll_view3d;
  ot->depends_on_cursor = set_pivot_depends_on_cursor;
  ot->poll_property = set_pivot_position_poll_property;
  ot->get_description = set_pivot_position_get_description;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
  RNA_def_enum(ot->srna,
               "mode",
               prop_sculpt_pivot_position_types,
               int(PivotPositionMode::Unmasked),
               "Mode",
               "");

  RNA_def_float(ot->srna,
                "mouse_x",
                0.0f,
                0.0f,
                FLT_MAX,
                "Mouse Position X",
                "Position of the mouse used for \"Surface\" and \"Active Vertex\" mode",
                0.0f,
                10000.0f);
  RNA_def_float(ot->srna,
                "mouse_y",
                0.0f,
                0.0f,
                FLT_MAX,
                "Mouse Position Y",
                "Position of the mouse used for \"Surface\" and \"Active Vertex\" mode",
                0.0f,
                10000.0f);
}

enum class ResetTransformGizmoMode {
  Rotation = 0,
  WorldRotation = 1,
  All = 2,
};

static EnumPropertyItem prop_reset_transform_gizmo_modes[] = {
    {int(ResetTransformGizmoMode::Rotation),
     "ROTATION",
     0,
     "Reset Rotation",
     "Align the pivot orientation to the object's local axes"},
    {int(ResetTransformGizmoMode::WorldRotation),
     "WORLD_ROTATION",
     0,
     "Align to World",
     "Align the pivot orientation to the world axes"},
    {int(ResetTransformGizmoMode::All),
     "ALL",
     0,
     "Reset Position and Rotation",
     "Reset the pivot to the object origin and local axes"},
    {0, nullptr, 0, nullptr, nullptr},
};

static wmOperatorStatus reset_transform_gizmo_exec(bContext *C, wmOperator *op)
{
  Object &ob = *CTX_data_active_object(C);
  Mesh &mesh = *id_cast<Mesh *>(ob.data);
  const ResetTransformGizmoMode mode = ResetTransformGizmoMode(RNA_enum_get(op->ptr, "mode"));

  const float3 init_pivot_pos = bke::paint::pivot_pos_get(mesh);
  const math::Quaternion init_pivot_rot = bke::paint::pivot_rot_get(mesh);

  switch (mode) {
    case ResetTransformGizmoMode::Rotation:
      bke::paint::pivot_rot_set(mesh, math::Quaternion::identity());
      break;
    case ResetTransformGizmoMode::WorldRotation: {
      bool is_negative = false;
      const float3x3 ortho_rot = orthonormalize_basis(float3x3(ob.object_to_world()),
                                                      &is_negative);

      float3x3 rot_local = math::transpose(ortho_rot);
      if (is_negative) {
        for (int col = 0; col < 3; col++) {
          rot_local[col][2] = -rot_local[col][2];
        }
        rot_local[0] = -rot_local[0];
      }
      bke::paint::pivot_rot_set(mesh, math::to_quaternion(rot_local));
      break;
    }
    case ResetTransformGizmoMode::All:
      bke::paint::pivot_pos_set(mesh, float3(0.0f));
      bke::paint::pivot_rot_set(mesh, math::Quaternion::identity());
      break;
  }

  transform_finish_pivot_only(C, ob, init_pivot_pos, init_pivot_rot, op->type->name, true);
  return OPERATOR_FINISHED;
}

static std::string reset_transform_gizmo_get_description(bContext * /*C*/,
                                                         wmOperatorType * /*ot*/,
                                                         PointerRNA *ptr)
{
  return enum_mode_description(prop_reset_transform_gizmo_modes, ptr);
}

void SCULPT_OT_reset_transform_gizmo(wmOperatorType *ot)
{
  ot->name = "Reset Transform Gizmo";
  ot->idname = "SCULPT_OT_reset_transform_gizmo";
  ot->description = "Reset the pivot position and/or orientation";

  ot->exec = reset_transform_gizmo_exec;
  ot->poll = sculpt_mode_poll_view3d;
  ot->get_description = reset_transform_gizmo_get_description;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
  RNA_def_enum(ot->srna,
               "mode",
               prop_reset_transform_gizmo_modes,
               int(ResetTransformGizmoMode::Rotation),
               "Mode",
               "");
}

}  // namespace blender::ed::sculpt_paint
