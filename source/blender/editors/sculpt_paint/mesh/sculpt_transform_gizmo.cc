/* SPDX-FileCopyrightText: 2026 Daschi
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edsculpt
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <optional>

#include "MEM_guardedalloc.h"

#include "BLI_enum_flags.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_utildefines.hh"

#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_space_types.h"
#include "DNA_userdef_types.h"
#include "DNA_view3d_types.h"
#include "DNA_workspace_types.h"

#include "BKE_context.hh"
#include "BKE_mesh.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_screen.hh"

#include "BLT_translation.hh"

#include "BLF_api.hh"

#include "GPU_state.hh"

#include "WM_api.hh"
#include "WM_message.hh"
#include "WM_types.hh"

#include "ED_gizmo_library.hh"
#include "ED_gizmo_utils.hh"
#include "ED_screen.hh"
#include "ED_sculpt.hh"
#include "ED_view3d.hh"

#include "UI_interface.hh"
#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_define.hh"
#include "RNA_prototypes.hh"

#include "sculpt_intern.hh"
#include "sculpt_undo.hh"

namespace blender::ed::sculpt_paint {

static constexpr float axis_line_width = 2.0f;
static constexpr float plane_handle_scale = 0.7f;
static constexpr float center_handle_scale = 0.2f;
static constexpr float min_scale = 0.001f;
static constexpr float snap_linear_step = 0.1f;
static constexpr float snap_angle_step = 5.0f * (std::numbers::pi_v<float> / 180.0f);

static constexpr float header_icon_size_px = 26.0f;
static constexpr float header_icon_spacing_px = 36.0f;
static constexpr float header_icon_margin_px = 14.0f;
static constexpr float header_pill_height_px = 38.0f;
static constexpr float header_pill_radius_px = 7.0f;
static constexpr float header_group_gap_px = 10.0f;

enum class ToolFlags : uint8_t {
  None = 0,
  Translate = (1 << 0),
  Rotate = (1 << 1),
  Scale = (1 << 2),
  All = Translate | Rotate | Scale,
};
ENUM_OPERATORS(ToolFlags);

struct AxisFadeRange {
  float min;
  float max;
};

static constexpr std::array<AxisFadeRange, 2> axis_fade_ranges = {{
    {0.02f, 0.1f},
    {0.175f, 0.25f},
}};

enum class TransformMode : int8_t {
  TranslateAxis = 0,
  TranslatePlane = 1,
  TranslateView = 2,
  RotateAxis = 3,
  RotateView = 4,
  RotateTrackball = 5,
  ScaleAxis = 6,
  ScalePlane = 7,
  ScaleUniform = 8,
};

enum class GizmoAxis : int8_t {
  TransX = 0,
  TransY,
  TransZ,
  TransC,
  TransXY,
  TransYZ,
  TransZX,

  RotX,
  RotY,
  RotZ,
  RotC,
  RotT,

  ScaleX,
  ScaleY,
  ScaleZ,
  ScaleC,
  ScaleXY,
  ScaleYZ,
  ScaleZX,

  Count,
};

static constexpr int gizmo_axis_count = int(GizmoAxis::Count);

enum class HeaderButton : int8_t {
  ResetRotation = 0,
  PivotOrigin,
  PivotUnmasked,
  GizmoLock,
  AlignToView,
  Count,
};

static constexpr int header_button_count = int(HeaderButton::Count);

enum class AxisCategory : int8_t {
  Translate = 0,
  Rotate = 1,
  Scale = 2,
};

struct GizmoAxisDesc {
  GizmoAxis id;
  AxisCategory category;
  int8_t axis;
  bool is_plane;
  bool view_aligned;
  bool hidden_in_view_aligned;
  TransformMode mode;
};

static constexpr std::array<GizmoAxisDesc, gizmo_axis_count> gizmo_axis_descs = {{
    {GizmoAxis::TransX,
     AxisCategory::Translate,
     0,
     false,
     false,
     false,
     TransformMode::TranslateAxis},
    {GizmoAxis::TransY,
     AxisCategory::Translate,
     1,
     false,
     false,
     false,
     TransformMode::TranslateAxis},
    {GizmoAxis::TransZ,
     AxisCategory::Translate,
     2,
     false,
     false,
     true,
     TransformMode::TranslateAxis},
    {GizmoAxis::TransC,
     AxisCategory::Translate,
     -1,
     false,
     true,
     false,
     TransformMode::TranslateView},
    {GizmoAxis::TransXY,
     AxisCategory::Translate,
     2,
     true,
     false,
     false,
     TransformMode::TranslatePlane},
    {GizmoAxis::TransYZ,
     AxisCategory::Translate,
     0,
     true,
     false,
     true,
     TransformMode::TranslatePlane},
    {GizmoAxis::TransZX,
     AxisCategory::Translate,
     1,
     true,
     false,
     true,
     TransformMode::TranslatePlane},

    {GizmoAxis::RotX, AxisCategory::Rotate, 0, false, false, true, TransformMode::RotateAxis},
    {GizmoAxis::RotY, AxisCategory::Rotate, 1, false, false, true, TransformMode::RotateAxis},
    {GizmoAxis::RotZ, AxisCategory::Rotate, 2, false, false, false, TransformMode::RotateAxis},
    {GizmoAxis::RotC, AxisCategory::Rotate, -1, false, true, true, TransformMode::RotateView},
    {GizmoAxis::RotT,
     AxisCategory::Rotate,
     -1,
     false,
     true,
     false,
     TransformMode::RotateTrackball},

    {GizmoAxis::ScaleX, AxisCategory::Scale, 0, false, false, false, TransformMode::ScaleAxis},
    {GizmoAxis::ScaleY, AxisCategory::Scale, 1, false, false, false, TransformMode::ScaleAxis},
    {GizmoAxis::ScaleZ, AxisCategory::Scale, 2, false, false, true, TransformMode::ScaleAxis},
    {GizmoAxis::ScaleC, AxisCategory::Scale, -1, false, true, false, TransformMode::ScaleUniform},
    {GizmoAxis::ScaleXY, AxisCategory::Scale, 2, true, false, false, TransformMode::ScalePlane},
    {GizmoAxis::ScaleYZ, AxisCategory::Scale, 0, true, false, true, TransformMode::ScalePlane},
    {GizmoAxis::ScaleZX, AxisCategory::Scale, 1, true, false, true, TransformMode::ScalePlane},
}};

struct LineRange {
  float start;
  float end;
};

struct TransformGizmoGroup {
  ToolFlags flags = ToolFlags::None;
  std::optional<GizmoAxis> modal_active_axis = std::nullopt;
  float rotation = 0.0f;
  float4x4 world_mat = float4x4::identity();
  std::array<wmGizmo *, gizmo_axis_count> gizmos = {};

  wmGizmo *&operator[](const GizmoAxis axis)
  {
    return gizmos[int(axis)];
  }

  wmGizmo *operator[](const GizmoAxis axis) const
  {
    return gizmos[int(axis)];
  }
};

struct TransformModalData {
  TransformMode mode = TransformMode::TranslateAxis;
  int axis = 0;
  bool gizmo_only = false;
  bool view_aligned = false;
  bool transform_started = false;

  float2 start_mval = float2(0.0f);
  std::optional<float2> pos_screen = std::nullopt;

  float3 init_pivot_pos = float3(0.0f);
  math::Quaternion init_pivot_rot = math::Quaternion::identity();

  float3x3 ob_to_world = float3x3::identity();
  float3x3 world_to_ob = float3x3::identity();
  float3x3 ob_rot_inv = float3x3::identity();
  bool ob_negative_scale = false;

  float3x3 basis_world = float3x3::identity();
  float3 pos_world = float3(0.0f);

  float3 view_right = float3(1, 0, 0);
  float3 view_up = float3(0, 1, 0);
  float3 view_forward = float3(0, 0, 1);
  float px_size = 0.01f;

  float3 active_axis_world = float3(0, 0, 1);
  std::optional<float> init_axis_offset = std::nullopt;
  float2 axis_screen_dir = float2(1, 0);

  std::optional<float3> init_plane_co = std::nullopt;

  float prev_raw_angle = 0.0f;
  int angle_rotations = 0;

  float gizmo_world_radius = 1.0f;

  float4x4 prev_total_delta = float4x4::identity();

  float3 live_translation = float3(0.0f);
  float3 live_rot_axis_world = float3(0.0f, 0.0f, 1.0f);
  float live_angle = 0.0f;
  float snap_angle_increment = 0.0f;
  float3 live_scale = float3(1.0f);
};

static void matrix_to_c(float dst[4][4], const float4x4 &src)
{
  std::memcpy(dst, src.ptr(), sizeof(float[4][4]));
}

static std::optional<GizmoAxis> find_gizmo_axis(const TransformGizmoGroup &ggd,
                                                const wmGizmo *target)
{
  for (const int i : IndexRange(gizmo_axis_count)) {
    if (ggd.gizmos[i] == target) {
      return GizmoAxis(i);
    }
  }
  return std::nullopt;
}

static const GizmoAxisDesc &gizmo_axis_desc_get(const GizmoAxis axis)
{
  return gizmo_axis_descs[int(axis)];
}

static ToolFlags tool_flag_for_category(const AxisCategory category)
{
  return ToolFlags(1 << int(category));
}

static AxisCategory transform_mode_category(const TransformMode mode)
{
  switch (mode) {
    case TransformMode::TranslateAxis:
    case TransformMode::TranslatePlane:
    case TransformMode::TranslateView:
      return AxisCategory::Translate;
    case TransformMode::RotateAxis:
    case TransformMode::RotateView:
    case TransformMode::RotateTrackball:
      return AxisCategory::Rotate;
    case TransformMode::ScaleAxis:
    case TransformMode::ScalePlane:
    case TransformMode::ScaleUniform:
      return AxisCategory::Scale;
  }
  BLI_assert_unreachable();
  return AxisCategory::Translate;
}

static bool is_gizmo_only_noop(const AxisCategory category,
                               const bool gizmo_only,
                               const bool view_aligned)
{
  return gizmo_only &&
         (category == AxisCategory::Scale || (view_aligned && category == AxisCategory::Rotate));
}

static bool is_gizmo_only_event(const ToolSettings &ts, const wmEvent *event)
{
  return ((ts.transform_flag & SCE_XFORM_SCULPT_PIVOT) != 0) ||
         ((event->modifier & KM_SHIFT) != 0);
}

static bool is_view_aligned(const ToolSettings &ts)
{
  return ts.sculpt != nullptr && (ts.sculpt->flags & SCULPT_TRANSFORM_ALIGN_VIEW) != 0;
}

static float3 ortho_perpendicular(const float3 &axis)
{
  const float3 fallback = (std::abs(axis.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) :
                                                      float3(0.0f, 1.0f, 0.0f);
  return math::normalize(math::cross(axis, fallback));
}

static float4x4 calc_gizmo_world_matrix(const Object &ob,
                                        const Mesh &mesh,
                                        const RegionView3D &rv3d,
                                        const bool use_view_aligned)
{
  const float4x4 &ob_to_world = ob.object_to_world();
  const float3 pos_local = bke::paint::pivot_pos_get(mesh);
  const float3 pos_world = math::transform_point(ob_to_world, pos_local);

  float3x3 raw;
  if (use_view_aligned) {
    raw = float3x3(float4x4(rv3d.viewinv));
  }
  else {
    const math::Quaternion q_local = bke::paint::pivot_rot_get(mesh);
    const float3x3 rot_local = math::from_rotation<float3x3>(q_local);
    const float3x3 ob_rot = math::normalize(float3x3(ob_to_world));
    raw = ob_rot * rot_local;
  }

  bool is_negative = false;
  float3x3 basis = orthonormalize_basis(raw, &is_negative);
  if (is_negative) {
    basis[2] = -basis[2];
  }

  return float4x4(float4(basis[0], 0.0f),
                  float4(basis[1], 0.0f),
                  float4(basis[2], 0.0f),
                  float4(pos_world, 1.0f));
}

static ToolFlags tool_flags_get(const ScrArea *area)
{
  const bToolRef *tref = area ? area->runtime.tool : nullptr;
  if (tref) {
    if (STREQ(tref->idname, "builtin.move")) {
      return ToolFlags::Translate;
    }
    if (STREQ(tref->idname, "builtin.rotate")) {
      return ToolFlags::Rotate;
    }
    if (STREQ(tref->idname, "builtin.scale")) {
      return ToolFlags::Scale;
    }
  }
  return ToolFlags::All;
}

static ToolFlags effective_tool_flags_get(const ScrArea &area, const ToolSettings &ts)
{
  ToolFlags flags = tool_flags_get(&area);
  if ((ts.transform_flag & SCE_XFORM_SCULPT_PIVOT) != 0) {
    if (flag_is_set(flags, ToolFlags::Translate | ToolFlags::Rotate)) {
      flags &= ~ToolFlags::Scale;
    }
    if (is_view_aligned(ts) && flag_is_set(flags, ToolFlags::Translate)) {
      flags &= ~ToolFlags::Rotate;
    }
  }
  return flags;
}

static LineRange gizmo_line_range(const ToolFlags flags, const AxisCategory category)
{
  float start = 0.2f;
  float end = 1.0f;

  switch (category) {
    case AxisCategory::Translate:
      if (flag_is_set(flags, ToolFlags::Scale | ToolFlags::Rotate)) {
        start = end - 0.125f;
      }
      if (flag_is_set(flags, ToolFlags::Rotate)) {
        constexpr float rotate_offset = 0.215f;
        start += rotate_offset;
        end += rotate_offset + 0.2f;
      }
      break;
    case AxisCategory::Scale:
      if (flag_is_set(flags, ToolFlags::Translate | ToolFlags::Rotate)) {
        end -= 0.225f;
      }
      break;
    case AxisCategory::Rotate:
      break;
  }

  return {start, end};
}

static float3 point_to_view_dir(const RegionView3D &rv3d, const float3 &world_co)
{
  float3 view_vec;
  ED_view3d_global_to_vector(&rv3d, world_co, view_vec);
  return view_vec;
}

static std::optional<float> ray_axis_param(const ARegion &region,
                                           const float2 &mval,
                                           const float3 &origin,
                                           const float3 &axis_dir)
{
  const RegionView3D &rv3d = *static_cast<const RegionView3D *>(region.regiondata);
  float3 ray_origin;
  float3 ray_dir;
  ED_view3d_win_to_ray(&region, mval, ray_origin, ray_dir);

  if (std::abs(math::dot(ray_dir, axis_dir)) > 0.995f) {
    return std::nullopt;
  }

  float3 i1;
  float3 i2;
  if (math::isect_line_line(origin, origin + axis_dir, ray_origin, ray_origin + ray_dir, i1, i2) ==
      0)
  {
    return std::nullopt;
  }

  if (rv3d.is_persp && math::dot(i2 - ray_origin, ray_dir) <= 0.0f) {
    return std::nullopt;
  }

  return math::dot(i1 - origin, axis_dir);
}

static std::optional<float3> ray_plane_hit(const ARegion &region,
                                           const float2 &mval,
                                           const float3 &plane_origin,
                                           const float3 &plane_normal)
{
  const RegionView3D *rv3d = static_cast<const RegionView3D *>(region.regiondata);
  float3 ray_origin;
  float3 ray_dir;
  ED_view3d_win_to_ray(&region, mval, ray_origin, ray_dir);

  const float denom = math::dot(ray_dir, plane_normal);
  if (std::abs(denom) < 1e-6f) {
    return std::nullopt;
  }

  const float lambda = math::dot(plane_origin - ray_origin, plane_normal) / denom;
  if (rv3d->is_persp && lambda <= 0.0f) {
    return std::nullopt;
  }

  return ray_origin + ray_dir * lambda;
}

static float snap_step(const float value, const float step)
{
  return std::round(value / step) * step;
}

static float unwrap_angle(const float raw, float &prev_raw, int &rotations)
{
  constexpr float pi = std::numbers::pi_v<float>;
  const float delta = raw - prev_raw;
  if (delta > pi) {
    rotations -= 1;
  }
  else if (delta < -pi) {
    rotations += 1;
  }
  prev_raw = raw;
  return raw + (2.0f * pi) * float(rotations);
}

static const EnumPropertyItem prop_transform_modes[] = {
    {int(TransformMode::TranslateAxis), "TRANSLATE_AXIS", 0, "Move Axis", ""},
    {int(TransformMode::TranslatePlane), "TRANSLATE_PLANE", 0, "Move Plane", ""},
    {int(TransformMode::TranslateView), "TRANSLATE_VIEW", 0, "Move View", ""},
    {int(TransformMode::RotateAxis), "ROTATE_AXIS", 0, "Rotate Axis", ""},
    {int(TransformMode::RotateView), "ROTATE_VIEW", 0, "Rotate View", ""},
    {int(TransformMode::RotateTrackball), "ROTATE_TRACKBALL", 0, "Trackball Rotate", ""},
    {int(TransformMode::ScaleAxis), "SCALE_AXIS", 0, "Scale Axis", ""},
    {int(TransformMode::ScalePlane), "SCALE_PLANE", 0, "Scale Plane", ""},
    {int(TransformMode::ScaleUniform), "SCALE_UNIFORM", 0, "Scale Uniform", ""},
    {0, nullptr, 0, nullptr, nullptr},
};

static void init_object_space_matrices(TransformModalData &md, const Object &ob)
{
  const float3x3 ob_mat3 = float3x3(ob.object_to_world());
  md.ob_to_world = ob_mat3;
  md.world_to_ob = math::invert(ob_mat3);
  md.ob_rot_inv = math::invert(math::normalize(ob_mat3));
  md.ob_negative_scale = math::determinant(ob_mat3) < 0.0f;
}

static float3x3 translation_basis_world(const TransformModalData &md)
{
  return (md.mode == TransformMode::TranslateView) ?
             float3x3(md.view_right, md.view_up, md.view_forward) :
             md.basis_world;
}

static wmOperatorStatus transform_invoke(bContext *C, wmOperator *op, const wmEvent *event)
{
  Object *ob = CTX_data_active_object(C);
  if (ob == nullptr || ob->type != OB_MESH || ob->runtime->sculpt_session == nullptr) {
    return OPERATOR_CANCELLED;
  }

  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = region ? static_cast<RegionView3D *>(region->regiondata) : nullptr;
  if (region == nullptr || rv3d == nullptr) {
    return OPERATOR_CANCELLED;
  }

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const TransformMode mode = TransformMode(RNA_enum_get(op->ptr, "mode"));
  const int axis = std::clamp(RNA_int_get(op->ptr, "axis"), 0, 2);

  const bool gizmo_only = is_gizmo_only_event(ts, event);
  const bool view_aligned = is_view_aligned(ts);

  if (is_gizmo_only_noop(transform_mode_category(mode), gizmo_only, view_aligned)) {
    return OPERATOR_CANCELLED;
  }

  if (!gizmo_only) {
    if (!shape_key_check(*ob, op->reports) || !sculpt_layer_check(*ob, op->reports)) {
      return OPERATOR_CANCELLED;
    }
  }

  Mesh &mesh = *id_cast<Mesh *>(ob->data);
  TransformModalData *md = MEM_new<TransformModalData>(__func__);
  md->mode = mode;
  md->axis = axis;
  md->gizmo_only = gizmo_only;
  md->view_aligned = view_aligned;
  md->start_mval = float2(float(event->mval[0]), float(event->mval[1]));

  md->init_pivot_pos = bke::paint::pivot_pos_get(mesh);
  md->init_pivot_rot = bke::paint::pivot_rot_get(mesh);
  bke::paint::pivot_rot_set(mesh, md->init_pivot_rot);

  init_object_space_matrices(*md, *ob);

  const float4x4 gizmo_world = calc_gizmo_world_matrix(*ob, mesh, *rv3d, view_aligned);
  md->basis_world = float3x3(gizmo_world);
  md->pos_world = float3(gizmo_world[3]);

  const float4x4 viewinv = float4x4(rv3d->viewinv);
  md->view_right = math::normalize(float3(viewinv[0]));
  md->view_up = math::normalize(float3(viewinv[1]));
  md->view_forward = math::normalize(float3(viewinv[2]));
  md->px_size = ED_view3d_pixel_size_no_ui_scale(rv3d, md->pos_world);

  float2 pos_screen;
  if (ED_view3d_project_float_global(region, md->pos_world, pos_screen, V3D_PROJ_TEST_NOP) ==
      V3D_PROJ_RET_OK)
  {
    md->pos_screen = pos_screen;
  }

  const ToolFlags flags = tool_flags_get(CTX_wm_area(C));
  const LineRange scale_range = gizmo_line_range(flags, AxisCategory::Scale);
  md->gizmo_world_radius = std::max(
      md->px_size * UI_SCALE_FAC * float(U.gizmo_size) * scale_range.end, 1e-4f);

  switch (mode) {
    case TransformMode::TranslateAxis:
    case TransformMode::ScaleAxis: {
      md->active_axis_world = md->basis_world[axis];
      md->init_axis_offset = ray_axis_param(
          *region, md->start_mval, md->pos_world, md->active_axis_world);
      float2 p1_screen;
      if (md->pos_screen.has_value() &&
          ED_view3d_project_float_global(
              region, md->pos_world + md->active_axis_world, p1_screen, V3D_PROJ_TEST_NOP) ==
              V3D_PROJ_RET_OK)
      {
        const float2 diff = p1_screen - *md->pos_screen;
        if (math::length_squared(diff) > 1e-4f) {
          md->axis_screen_dir = math::normalize(diff);
        }
      }
      break;
    }
    case TransformMode::TranslatePlane:
    case TransformMode::ScalePlane: {
      md->active_axis_world = md->basis_world[axis];
      const float3 view_vec = point_to_view_dir(*rv3d, md->pos_world);
      if (std::abs(math::dot(view_vec, md->active_axis_world)) > 0.08f) {
        md->init_plane_co = ray_plane_hit(
            *region, md->start_mval, md->pos_world, md->active_axis_world);
      }
      break;
    }
    case TransformMode::RotateAxis:
    case TransformMode::RotateView: {
      md->active_axis_world = (mode == TransformMode::RotateView) ? md->view_forward :
                                                                    md->basis_world[axis];
      const float3 view_vec = point_to_view_dir(*rv3d, md->pos_world);
      if (std::abs(math::dot(view_vec, md->active_axis_world)) > 0.08f) {
        md->init_plane_co = ray_plane_hit(
            *region, md->start_mval, md->pos_world, md->active_axis_world);
        if (md->init_plane_co.has_value() &&
            math::length_squared(*md->init_plane_co - md->pos_world) < 1e-8f)
        {
          md->init_plane_co.reset();
        }
      }
      break;
    }
    case TransformMode::TranslateView:
    case TransformMode::RotateTrackball:
    case TransformMode::ScaleUniform:
      break;
  }

  op->customdata = md;

  WM_event_add_modal_handler(C, op);
  return OPERATOR_RUNNING_MODAL;
}

static std::optional<float> calc_axis_drag_delta(const ARegion &region,
                                                 const TransformModalData &md,
                                                 const float2 &mval)
{
  if (md.init_axis_offset.has_value()) {
    if (const std::optional<float> curr_offset = ray_axis_param(
            region, mval, md.pos_world, md.active_axis_world))
    {
      return *curr_offset - *md.init_axis_offset;
    }
    return std::nullopt;
  }
  return math::dot(mval - md.start_mval, md.axis_screen_dir) * md.px_size;
}

static float calc_screen_scale(const TransformModalData &md, const float2 &mval)
{
  if (md.pos_screen.has_value()) {
    const float d0 = math::distance(md.start_mval, *md.pos_screen);
    if (d0 > 8.0f) {
      const float d1 = math::distance(mval, *md.pos_screen);
      return std::max(d1 / d0, min_scale);
    }
  }
  return std::max(std::pow(2.0f, (mval.x - md.start_mval.x) / 200.0f), min_scale);
}

static void apply_rotation_delta(const TransformModalData &md,
                                 const float3 &axis_world,
                                 const float angle,
                                 float4x4 &r_total_delta,
                                 math::Quaternion &r_pivot_rot)
{
  const float3x3 rot_world = math::from_rotation<float3x3>(math::AxisAngle(axis_world, angle));
  const float4x4 rot_obj(md.world_to_ob * rot_world * md.ob_to_world);
  r_total_delta = math::from_origin_transform(rot_obj, md.init_pivot_pos);

  float3 local_axis;
  if (md.mode == TransformMode::RotateAxis && !md.view_aligned) {
    float3 unit_e(0.0f);
    unit_e[md.axis] = 1.0f;
    local_axis = math::transform_point(md.init_pivot_rot, unit_e);
  }
  else {
    local_axis = math::normalize(md.ob_rot_inv * axis_world);
  }

  if (!math::is_zero(local_axis)) {
    const float local_angle = md.ob_negative_scale ? -angle : angle;
    const math::Quaternion delta_q = math::to_quaternion(math::AxisAngle(local_axis, local_angle));
    r_pivot_rot = math::normalize(delta_q * md.init_pivot_rot);
  }
}

static float4x4 calc_scale_delta(const TransformModalData &md,
                                 const float3 &scale_vec,
                                 const bool use_basis)
{
  float4x4 scale_mat = math::from_scale<float4x4>(scale_vec);
  if (use_basis) {
    if (md.view_aligned) {
      const float3x3 s_world = md.basis_world * math::from_scale<float3x3>(scale_vec) *
                               math::transpose(md.basis_world);
      scale_mat = float4x4(md.world_to_ob * s_world * md.ob_to_world);
    }
    else {
      const float4x4 g_rot = math::from_rotation<float4x4>(md.init_pivot_rot);
      scale_mat = g_rot * scale_mat * math::transpose(g_rot);
    }
  }
  return math::from_origin_transform(scale_mat, md.init_pivot_pos);
}

static std::optional<float3> calc_translate_world_delta(const ARegion &region,
                                                        const TransformModalData &md,
                                                        const float2 &mval,
                                                        const bool use_snap)
{
  switch (md.mode) {
    case TransformMode::TranslateAxis: {
      const std::optional<float> delta_opt = calc_axis_drag_delta(region, md, mval);
      if (!delta_opt.has_value()) {
        return std::nullopt;
      }
      const float delta_t = use_snap ? snap_step(*delta_opt, snap_linear_step) : *delta_opt;
      return md.active_axis_world * delta_t;
    }
    case TransformMode::TranslatePlane: {
      float3 delta_world;
      if (md.init_plane_co.has_value()) {
        const std::optional<float3> hit = ray_plane_hit(
            region, mval, md.pos_world, md.active_axis_world);
        if (!hit.has_value()) {
          return std::nullopt;
        }
        delta_world = *hit - *md.init_plane_co;
      }
      else {
        const float2 delta_px = mval - md.start_mval;
        const float3 free_world = (md.view_right * delta_px.x + md.view_up * delta_px.y) *
                                  md.px_size;
        delta_world = free_world -
                      md.active_axis_world * math::dot(free_world, md.active_axis_world);
      }

      if (use_snap) {
        const float3 &u = md.basis_world[(md.axis + 1) % 3];
        const float3 &v = md.basis_world[(md.axis + 2) % 3];
        delta_world = u * snap_step(math::dot(delta_world, u), snap_linear_step) +
                      v * snap_step(math::dot(delta_world, v), snap_linear_step);
      }
      return delta_world;
    }
    case TransformMode::TranslateView: {
      float2 delta = (mval - md.start_mval) * md.px_size;
      if (use_snap) {
        delta = float2(snap_step(delta.x, snap_linear_step), snap_step(delta.y, snap_linear_step));
      }
      return md.view_right * delta.x + md.view_up * delta.y;
    }
    default:
      BLI_assert_unreachable();
      return std::nullopt;
  }
}

static bool calc_rotate_delta(const ARegion &region,
                              const RegionView3D &rv3d,
                              TransformModalData &md,
                              const float2 &mval,
                              const bool use_snap,
                              float4x4 &r_total_delta,
                              math::Quaternion &r_pivot_rot,
                              float &r_snap_angle_inc)
{
  if (md.mode == TransformMode::RotateTrackball) {
    const float2 delta_px = mval - md.start_mval;
    const float drag_len = math::length(delta_px);
    float angle = drag_len * (std::numbers::pi_v<float> / 200.0f);
    if (use_snap) {
      angle = snap_step(angle, snap_angle_step);
      r_snap_angle_inc = snap_angle_step;
    }

    md.live_angle = angle;
    if (drag_len > 1e-4f) {
      const float3 rot_axis_world = math::normalize(md.view_right * (-delta_px.y) +
                                                    md.view_up * delta_px.x);
      md.live_rot_axis_world = rot_axis_world;
      if (std::abs(angle) > 1e-7f) {
        apply_rotation_delta(md, rot_axis_world, angle, r_total_delta, r_pivot_rot);
      }
    }
    else {
      md.live_rot_axis_world = md.view_forward;
    }
    return true;
  }

  float theta = 0.0f;
  if (md.init_plane_co.has_value()) {
    const std::optional<float3> hit = ray_plane_hit(
        region, mval, md.pos_world, md.active_axis_world);
    if (!hit.has_value()) {
      return false;
    }
    const float3 v0 = *md.init_plane_co - md.pos_world;
    const float3 v1 = *hit - md.pos_world;
    const float len0_sq = math::length_squared(v0);
    const float len1_sq = math::length_squared(v1);
    if (len0_sq <= 1e-8f || len1_sq <= 1e-8f) {
      return false;
    }
    const float3 v0_n = v0 / std::sqrt(len0_sq);
    const float3 v1_n = v1 / std::sqrt(len1_sq);
    const float raw = std::atan2(math::dot(math::cross(v0_n, v1_n), md.active_axis_world),
                                 math::dot(v0_n, v1_n));
    theta = unwrap_angle(raw, md.prev_raw_angle, md.angle_rotations);
  }
  else if (md.pos_screen.has_value()) {
    const float2 v0 = md.start_mval - *md.pos_screen;
    const float2 v1 = mval - *md.pos_screen;
    const float len0 = math::length(v0);
    const float len1 = math::length(v1);
    if (len0 <= 4.0f || len1 <= 4.0f) {
      return false;
    }
    const float2 v0_n = v0 / len0;
    const float2 v1_n = v1 / len1;
    float raw = std::atan2(v0_n.x * v1_n.y - v0_n.y * v1_n.x, math::dot(v0_n, v1_n));
    if (math::dot(point_to_view_dir(rv3d, md.pos_world), md.active_axis_world) < 0.0f) {
      raw = -raw;
    }
    theta = unwrap_angle(raw, md.prev_raw_angle, md.angle_rotations);
  }
  else {
    return false;
  }

  if (use_snap) {
    theta = snap_step(theta, snap_angle_step);
    r_snap_angle_inc = snap_angle_step;
  }

  md.live_angle = theta;
  md.live_rot_axis_world = md.active_axis_world;

  if (std::abs(theta) > 1e-7f) {
    apply_rotation_delta(md, md.active_axis_world, theta, r_total_delta, r_pivot_rot);
  }
  return true;
}

static std::optional<float> calc_scale_factor(const ARegion &region,
                                              const TransformModalData &md,
                                              const float2 &mval,
                                              const bool use_snap)
{
  float s = 1.0f;
  switch (md.mode) {
    case TransformMode::ScaleAxis: {
      const std::optional<float> delta_opt = calc_axis_drag_delta(region, md, mval);
      if (!delta_opt.has_value()) {
        return std::nullopt;
      }
      s = std::max(1.0f + (*delta_opt) / md.gizmo_world_radius, min_scale);
      break;
    }
    case TransformMode::ScalePlane: {
      if (md.init_plane_co.has_value()) {
        const std::optional<float3> hit = ray_plane_hit(
            region, mval, md.pos_world, md.active_axis_world);
        if (!hit.has_value()) {
          return std::nullopt;
        }
        const float3 v0 = *md.init_plane_co - md.pos_world;
        const float r0 = math::length(v0);
        if (r0 <= 1e-5f) {
          return std::nullopt;
        }
        const float proj = math::dot(*hit - md.pos_world, v0 / r0);
        s = std::max(proj / r0, min_scale);
      }
      else {
        s = calc_screen_scale(md, mval);
      }
      break;
    }
    case TransformMode::ScaleUniform:
      s = calc_screen_scale(md, mval);
      break;
    default:
      BLI_assert_unreachable();
      return std::nullopt;
  }

  if (use_snap) {
    s = std::max(snap_step(s, snap_linear_step), snap_linear_step);
  }
  return s;
}

static void transform_apply_mouse(bContext *C,
                                  Object &ob,
                                  TransformModalData &md,
                                  const float2 &mval,
                                  const bool use_snap,
                                  const char *undo_name)
{
  const ARegion &region = *CTX_wm_region(C);
  const RegionView3D &rv3d = *static_cast<const RegionView3D *>(region.regiondata);
  Mesh &mesh = *id_cast<Mesh *>(ob.data);

  float3 curr_pivot_pos = md.init_pivot_pos;
  math::Quaternion curr_pivot_rot = md.init_pivot_rot;
  float4x4 total_delta = float4x4::identity();
  float snap_angle_inc = 0.0f;

  switch (transform_mode_category(md.mode)) {
    case AxisCategory::Translate: {
      const std::optional<float3> delta_world = calc_translate_world_delta(
          region, md, mval, use_snap);
      if (!delta_world.has_value()) {
        return;
      }
      const float3 delta_obj = md.world_to_ob * (*delta_world);
      md.live_translation = math::transpose(translation_basis_world(md)) * (*delta_world);
      curr_pivot_pos = md.init_pivot_pos + delta_obj;
      total_delta = math::from_location<float4x4>(delta_obj);
      break;
    }
    case AxisCategory::Rotate:
      if (!calc_rotate_delta(
              region, rv3d, md, mval, use_snap, total_delta, curr_pivot_rot, snap_angle_inc))
      {
        return;
      }
      break;
    case AxisCategory::Scale: {
      const std::optional<float> s_opt = calc_scale_factor(region, md, mval, use_snap);
      if (!s_opt.has_value()) {
        return;
      }
      float3 s_vec(*s_opt);
      if (md.mode == TransformMode::ScaleAxis) {
        s_vec = float3(1.0f);
        s_vec[md.axis] = *s_opt;
      }
      else if (md.mode == TransformMode::ScalePlane) {
        s_vec[md.axis] = 1.0f;
      }
      md.live_scale = s_vec;
      total_delta = calc_scale_delta(md, s_vec, md.mode != TransformMode::ScaleUniform);
      break;
    }
  }

  md.snap_angle_increment = snap_angle_inc;

  if (!md.gizmo_only && !md.transform_started) {
    if (total_delta == float4x4::identity()) {
      ED_region_tag_redraw(CTX_wm_region(C));
      return;
    }
    transform_begin(C, ob, md.start_mval, undo_name);
    md.transform_started = true;
  }

  bke::paint::pivot_pos_set(mesh, curr_pivot_pos);
  bke::paint::pivot_rot_set(mesh, curr_pivot_rot);

  if (!md.gizmo_only) {
    const float4x4 step_delta = total_delta * math::invert(md.prev_total_delta);
    md.prev_total_delta = total_delta;
    transform_update_from_delta(C, ob, total_delta, step_delta, md.init_pivot_pos, curr_pivot_pos);
  }

  ED_region_tag_redraw(CTX_wm_region(C));
}

static void transform_cancel_cb(bContext *C, wmOperator *op)
{
  TransformModalData *md = static_cast<TransformModalData *>(op->customdata);
  if (md == nullptr) {
    return;
  }
  Object *ob = CTX_data_active_object(C);
  if (ob && ob->type == OB_MESH && ob->runtime->sculpt_session) {
    Mesh &mesh = *id_cast<Mesh *>(ob->data);
    bke::paint::pivot_pos_set(mesh, md->init_pivot_pos);
    bke::paint::pivot_rot_set(mesh, md->init_pivot_rot);
    if (!md->gizmo_only && md->transform_started) {
      transform_cancel(C, *ob);
    }
  }
  else if (!md->gizmo_only && md->transform_started) {
    undo::push_cancel();
  }
  if (ARegion *region = CTX_wm_region(C)) {
    ED_region_tag_redraw(region);
  }
  MEM_delete(md);
  op->customdata = nullptr;
}

static void store_transform_props(PointerRNA *ptr, const TransformModalData &md)
{
  const float3x3 exec_basis = translation_basis_world(md);
  const float4 init_rot(md.init_pivot_rot);

  RNA_float_set_array(ptr, "value", md.live_translation);
  RNA_float_set(ptr, "angle", md.live_angle);
  RNA_float_set_array(ptr, "scale", md.live_scale);
  RNA_boolean_set(ptr, "gizmo_only", md.gizmo_only);
  RNA_boolean_set(ptr, "view_aligned", md.view_aligned);
  RNA_float_set_array(ptr, "axis_world", md.live_rot_axis_world);
  RNA_float_set_array(ptr, "basis_world", &exec_basis[0][0]);
  RNA_float_set_array(ptr, "init_pivot_pos", md.init_pivot_pos);
  RNA_float_set_array(ptr, "init_pivot_rot", init_rot);
}

static wmOperatorStatus transform_exec(bContext *C, wmOperator *op)
{
  Object *ob = CTX_data_active_object(C);
  if (ob == nullptr || ob->type != OB_MESH || ob->runtime->sculpt_session == nullptr) {
    return OPERATOR_CANCELLED;
  }

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  Mesh &mesh = *id_cast<Mesh *>(ob->data);

  TransformModalData md;
  md.mode = TransformMode(RNA_enum_get(op->ptr, "mode"));
  md.axis = std::clamp(RNA_int_get(op->ptr, "axis"), 0, 2);
  md.gizmo_only = RNA_boolean_get(op->ptr, "gizmo_only");
  md.view_aligned = RNA_struct_property_is_set(op->ptr, "view_aligned") ?
                        RNA_boolean_get(op->ptr, "view_aligned") :
                        is_view_aligned(ts);

  const AxisCategory category = transform_mode_category(md.mode);
  if (is_gizmo_only_noop(category, md.gizmo_only, md.view_aligned)) {
    md.gizmo_only = false;
  }

  if (!md.gizmo_only) {
    if (!shape_key_check(*ob, op->reports) || !sculpt_layer_check(*ob, op->reports)) {
      return OPERATOR_CANCELLED;
    }
  }

  if (RNA_struct_property_is_set(op->ptr, "init_pivot_pos")) {
    RNA_float_get_array(op->ptr, "init_pivot_pos", md.init_pivot_pos);
  }
  else {
    md.init_pivot_pos = bke::paint::pivot_pos_get(mesh);
  }

  if (RNA_struct_property_is_set(op->ptr, "init_pivot_rot")) {
    float4 init_rot;
    RNA_float_get_array(op->ptr, "init_pivot_rot", init_rot);
    md.init_pivot_rot = math::normalize(math::Quaternion(init_rot));
  }
  else {
    md.init_pivot_rot = bke::paint::pivot_rot_get(mesh);
  }

  init_object_space_matrices(md, *ob);

  if (RNA_struct_property_is_set(op->ptr, "basis_world")) {
    RNA_float_get_array(op->ptr, "basis_world", &md.basis_world[0][0]);
  }
  else if (const ARegion *region = CTX_wm_region(C)) {
    if (const RegionView3D *rv3d = static_cast<const RegionView3D *>(region->regiondata)) {
      if (md.mode == TransformMode::TranslateView) {
        const float4x4 viewinv = float4x4(rv3d->viewinv);
        md.basis_world = float3x3(math::normalize(float3(viewinv[0])),
                                  math::normalize(float3(viewinv[1])),
                                  math::normalize(float3(viewinv[2])));
      }
      else {
        md.basis_world = float3x3(calc_gizmo_world_matrix(*ob, mesh, *rv3d, md.view_aligned));
      }
    }
  }

  float3 curr_pivot_pos = md.init_pivot_pos;
  math::Quaternion curr_pivot_rot = md.init_pivot_rot;
  float4x4 total_delta = float4x4::identity();

  switch (category) {
    case AxisCategory::Translate: {
      float3 value;
      RNA_float_get_array(op->ptr, "value", value);
      const float3 delta_world = md.basis_world * value;
      const float3 delta_obj = md.world_to_ob * delta_world;
      curr_pivot_pos = md.init_pivot_pos + delta_obj;
      total_delta = math::from_location<float4x4>(delta_obj);
      break;
    }
    case AxisCategory::Rotate: {
      const float angle = RNA_float_get(op->ptr, "angle");
      float3 axis_world = md.basis_world[md.axis];
      if (RNA_struct_property_is_set(op->ptr, "axis_world")) {
        RNA_float_get_array(op->ptr, "axis_world", axis_world);
      }
      if (std::abs(angle) > 1e-7f && !math::is_zero(axis_world)) {
        axis_world = math::normalize(axis_world);
        apply_rotation_delta(md, axis_world, angle, total_delta, curr_pivot_rot);
      }
      break;
    }
    case AxisCategory::Scale: {
      float3 scale(1.0f);
      RNA_float_get_array(op->ptr, "scale", scale);
      scale = math::max(scale, float3(min_scale));
      total_delta = calc_scale_delta(md, scale, md.mode != TransformMode::ScaleUniform);
      break;
    }
  }

  if (md.gizmo_only) {
    bke::paint::pivot_pos_set(mesh, curr_pivot_pos);
    bke::paint::pivot_rot_set(mesh, curr_pivot_rot);

    transform_finish_pivot_only(
        C, *ob, md.init_pivot_pos, md.init_pivot_rot, op->type->name, true);
    return OPERATOR_FINISHED;
  }

  bke::paint::pivot_pos_set(mesh, md.init_pivot_pos);
  bke::paint::pivot_rot_set(mesh, md.init_pivot_rot);
  transform_begin(C, *ob, float2(0.0f), op->type->name);
  bke::paint::pivot_pos_set(mesh, curr_pivot_pos);
  bke::paint::pivot_rot_set(mesh, curr_pivot_rot);
  transform_update_from_delta(C, *ob, total_delta, total_delta, md.init_pivot_pos, curr_pivot_pos);
  transform_end(C, *ob);
  return OPERATOR_FINISHED;
}

static void transform_ui(bContext * /*C*/, wmOperator *op)
{
  ui::Layout &layout = *op->layout;
  layout.use_property_split_set(true);
  layout.use_property_decorate_set(false);

  const TransformMode mode = TransformMode(RNA_enum_get(op->ptr, "mode"));
  const AxisCategory category = transform_mode_category(mode);
  const bool view_aligned = RNA_boolean_get(op->ptr, "view_aligned");

  switch (category) {
    case AxisCategory::Translate:
      layout.prop(op->ptr, "value", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    case AxisCategory::Rotate:
      layout.prop(op->ptr, "angle", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
    case AxisCategory::Scale:
      layout.prop(op->ptr, "scale", UI_ITEM_NONE, std::nullopt, ICON_NONE);
      break;
  }

  if (!is_gizmo_only_noop(category, true, view_aligned)) {
    layout.prop(op->ptr, "gizmo_only", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
}

static wmOperatorStatus transform_modal(bContext *C, wmOperator *op, const wmEvent *event)
{
  TransformModalData *md = static_cast<TransformModalData *>(op->customdata);
  Object *ob = CTX_data_active_object(C);
  if (md == nullptr || ob == nullptr || ob->type != OB_MESH ||
      ob->runtime->sculpt_session == nullptr)
  {
    transform_cancel_cb(C, op);
    return OPERATOR_CANCELLED;
  }

  if ((event->type == EVT_ESCKEY && event->val == KM_PRESS) ||
      (event->type == RIGHTMOUSE && event->val == KM_PRESS))
  {
    transform_cancel_cb(C, op);
    return OPERATOR_CANCELLED;
  }

  if ((event->type == LEFTMOUSE && event->val == KM_RELEASE) ||
      (ELEM(event->type, EVT_RETKEY, EVT_PADENTER) && event->val == KM_PRESS))
  {
    bool did_change = false;
    if (!md->gizmo_only) {
      if (md->transform_started) {
        store_transform_props(op->ptr, *md);
        transform_end(C, *ob);
        did_change = true;
      }
    }
    else {
      const Mesh &mesh = *id_cast<const Mesh *>(ob->data);
      const float3 curr_pivot_pos = bke::paint::pivot_pos_get(mesh);
      const math::Quaternion curr_pivot_rot = bke::paint::pivot_rot_get(mesh);
      if (curr_pivot_pos != md->init_pivot_pos ||
          float4(curr_pivot_rot) != float4(md->init_pivot_rot))
      {
        store_transform_props(op->ptr, *md);
        transform_finish_pivot_only(
            C, *ob, md->init_pivot_pos, md->init_pivot_rot, op->type->name);
        did_change = true;
      }
    }
    MEM_delete(md);
    op->customdata = nullptr;
    return did_change ? OPERATOR_FINISHED : OPERATOR_CANCELLED;
  }

  if (ELEM(event->type, MOUSEMOVE, EVT_LEFTCTRLKEY, EVT_RIGHTCTRLKEY)) {
    const float2 mval(float(event->mval[0]), float(event->mval[1]));
    const bool use_snap = (event->modifier & KM_CTRL) != 0;
    transform_apply_mouse(C, *ob, *md, mval, use_snap, op->type->name);
  }

  return OPERATOR_RUNNING_MODAL;
}

void SCULPT_OT_transform(wmOperatorType *ot)
{
  ot->name = "Transform";
  ot->idname = "SCULPT_OT_transform";
  ot->description = "Transform the geometry or pivot";

  ot->invoke = transform_invoke;
  ot->modal = transform_modal;
  ot->exec = transform_exec;
  ot->cancel = transform_cancel_cb;
  ot->poll = sculpt_mode_poll_view3d;
  ot->ui = transform_ui;

  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;

  PropertyRNA *prop;
  RNA_def_enum(ot->srna,
               "mode",
               prop_transform_modes,
               int(TransformMode::TranslateAxis),
               "Mode",
               "Type of transform operation");
  RNA_def_int(ot->srna, "axis", 0, 0, 2, "Axis", "Axis or plane normal index", 0, 2);

  prop = RNA_def_float_translation(
      ot->srna, "value", 3, float3(0.0f), -FLT_MAX, FLT_MAX, "Move", "", -FLT_MAX, FLT_MAX);
  RNA_def_property_flag(prop, PROP_SKIP_SAVE);

  prop = RNA_def_float(ot->srna,
                       "angle",
                       0.0f,
                       -FLT_MAX,
                       FLT_MAX,
                       "Angle",
                       "Rotation angle",
                       -2.0f * std::numbers::pi_v<float>,
                       2.0f * std::numbers::pi_v<float>);
  RNA_def_property_subtype(prop, PROP_ANGLE);
  RNA_def_property_flag(prop, PROP_SKIP_SAVE);

  prop = RNA_def_float_vector(
      ot->srna, "scale", 3, float3(1.0f), min_scale, FLT_MAX, "Scale", "", 0.01f, 100.0f);
  RNA_def_property_subtype(prop, PROP_XYZ);
  RNA_def_property_flag(prop, PROP_SKIP_SAVE);

  prop = RNA_def_boolean(ot->srna,
                         "gizmo_only",
                         false,
                         "Transform Pivot",
                         "Transform the pivot, leaving the shape in place");
  RNA_def_property_flag(prop, PROP_SKIP_SAVE);

  prop = RNA_def_boolean(ot->srna, "view_aligned", false, "Align to View", "");
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);

  prop = RNA_def_float_vector(ot->srna,
                              "axis_world",
                              3,
                              float3(0.0f, 0.0f, 1.0f),
                              -FLT_MAX,
                              FLT_MAX,
                              "Axis (World)",
                              "",
                              -FLT_MAX,
                              FLT_MAX);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);

  prop = RNA_def_float_matrix(
      ot->srna, "basis_world", 3, 3, nullptr, -FLT_MAX, FLT_MAX, "Basis", "", -FLT_MAX, FLT_MAX);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);

  prop = RNA_def_float_vector(ot->srna,
                              "init_pivot_pos",
                              3,
                              float3(0.0f),
                              -FLT_MAX,
                              FLT_MAX,
                              "Initial Pivot Position",
                              "",
                              -FLT_MAX,
                              FLT_MAX);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);

  prop = RNA_def_float_vector(ot->srna,
                              "init_pivot_rot",
                              4,
                              float4(1.0f, 0.0f, 0.0f, 0.0f),
                              -1.0f,
                              1.0f,
                              "Initial Pivot Rotation",
                              "",
                              -1.0f,
                              1.0f);
  RNA_def_property_flag(prop, PROP_HIDDEN | PROP_SKIP_SAVE);
}

static void dial_rotation_get(const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, void *value)
{
  const TransformGizmoGroup *ggd = static_cast<const TransformGizmoGroup *>(
      gz_prop->custom_func.user_data);
  *static_cast<float *>(value) = ggd->rotation;
}

static void dial_rotation_set(const wmGizmo * /*gz*/, wmGizmoProperty *gz_prop, const void *value)
{
  TransformGizmoGroup *ggd = static_cast<TransformGizmoGroup *>(gz_prop->custom_func.user_data);
  ggd->rotation = *static_cast<const float *>(value);
}

static float4x4 calc_dial_matrix_basis(const ARegion &region,
                                       const float3 &axis,
                                       const float3 &center_global,
                                       const float2 &mval_init)
{
  const float3 col2 = math::normalize(axis);
  float3 col1;
  if (const std::optional<float3> hit = ray_plane_hit(region, mval_init, center_global, col2)) {
    const float3 dir = *hit - center_global;
    col1 = math::is_zero(dir) ? ortho_perpendicular(col2) : math::normalize(dir);
  }
  else {
    col1 = ortho_perpendicular(col2);
  }
  const float3 col0 = math::cross(col1, col2);

  return float4x4(
      float4(col0, 0.0f), float4(col1, 0.0f), float4(col2, 0.0f), float4(center_global, 1.0f));
}

static void gizmo_setup_default_matrix(wmGizmo &gz, const GizmoAxis axis)
{
  constexpr float inv_sqrt2 = std::numbers::sqrt2_v<float> * 0.5f;
  static const std::array<float3x3, 3> axis_default_mats = {{
      float3x3(float3(0.0f, -1.0f, 0.0f), float3(0.0f, 0.0f, -1.0f), float3(1.0f, 0.0f, 0.0f)),
      float3x3(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, -1.0f), float3(0.0f, 1.0f, 0.0f)),
      float3x3::identity(),
  }};

  static const std::array<float3x3, 3> plane_default_mats = {{
      float3x3(float3(0.0f, -inv_sqrt2, inv_sqrt2),
               float3(1.0f, 0.0f, 0.0f),
               float3(0.0f, inv_sqrt2, inv_sqrt2)),
      float3x3(float3(inv_sqrt2, 0.0f, -inv_sqrt2),
               float3(0.0f, 1.0f, 0.0f),
               float3(inv_sqrt2, 0.0f, inv_sqrt2)),
      float3x3(float3(-inv_sqrt2, inv_sqrt2, 0.0f),
               float3(0.0f, 0.0f, 1.0f),
               float3(inv_sqrt2, inv_sqrt2, 0.0f)),
  }};

  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (desc.axis < 0) {
    matrix_to_c(gz.matrix_offset, float4x4::identity());
    return;
  }
  const float3x3 &rot = desc.is_plane ? plane_default_mats[desc.axis] :
                                        axis_default_mats[desc.axis];
  matrix_to_c(gz.matrix_offset, float4x4(rot));
}

static void gizmo_setup_draw_default(wmGizmo &gz, const GizmoAxis axis)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  gizmo_setup_default_matrix(gz, axis);

  if (desc.is_plane) {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_ARROW_STYLE_PLANE);
    RNA_enum_set(gz.ptr, "draw_options", 0);
    RNA_float_set(gz.ptr, "length", plane_handle_scale);
    WM_gizmo_set_line_width(&gz, 1.0f);
    return;
  }

  if (desc.category == AxisCategory::Rotate) {
    if (axis == GizmoAxis::RotT) {
      RNA_enum_set(gz.ptr, "draw_options", ED_GIZMO_DIAL_DRAW_FLAG_FILL);
      WM_gizmo_set_flag(&gz, WM_GIZMO_SELECT_BACKGROUND, true);
      WM_gizmo_set_flag(&gz, WM_GIZMO_DRAW_HOVER, true);
      WM_gizmo_set_scale(&gz, 1.0f);
      WM_gizmo_set_line_width(&gz, axis_line_width);
    }
    else if (axis == GizmoAxis::RotC) {
      RNA_enum_set(gz.ptr, "draw_options", ED_GIZMO_DIAL_DRAW_FLAG_NOP);
      WM_gizmo_set_flag(&gz, WM_GIZMO_DRAW_VALUE, true);
      WM_gizmo_set_scale(&gz, 1.2f);
      WM_gizmo_set_line_width(&gz, axis_line_width);
    }
    else {
      RNA_enum_set(gz.ptr, "draw_options", ED_GIZMO_DIAL_DRAW_FLAG_CLIP);
      WM_gizmo_set_flag(&gz, WM_GIZMO_DRAW_VALUE, true);
      WM_gizmo_set_scale(&gz, 1.0f);
      WM_gizmo_set_line_width(&gz, axis_line_width + 1.0f);
    }
    RNA_float_set(gz.ptr, "incremental_angle", 0.0f);
    gz.select_bias = 0.0f;
    return;
  }

  WM_gizmo_set_line_width(&gz, axis_line_width);

  if (axis == GizmoAxis::TransC) {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_PRIMITIVE_STYLE_CIRCLE);
    RNA_boolean_set(gz.ptr, "draw_inner", false);
    WM_gizmo_set_scale(&gz, center_handle_scale);
    gz.select_bias = 2.0f;
  }
  else if (axis == GizmoAxis::ScaleC) {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_PRIMITIVE_STYLE_ANNULUS);
    RNA_boolean_set(gz.ptr, "draw_inner", false);
    RNA_float_set(gz.ptr, "arc_inner_factor", 6.0f);
    WM_gizmo_set_scale(&gz, center_handle_scale);
    gz.select_bias = -2.0f;
  }
  else if (desc.category == AxisCategory::Translate) {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_ARROW_STYLE_NORMAL);
  }
  else {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_ARROW_STYLE_BOX);
    RNA_enum_set(gz.ptr, "draw_options", ED_GIZMO_ARROW_DRAW_FLAG_STEM);
  }
}

static void gizmo_setup_draw_from_tool_flags(wmGizmo &gz,
                                             const GizmoAxis axis,
                                             const ToolFlags flags)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (desc.category == AxisCategory::Rotate) {
    gz.select_bias = (flag_is_set(flags, ToolFlags::Scale) &&
                      flag_is_set(flags, ToolFlags::Rotate)) ?
                         -2.0f :
                         0.0f;
    return;
  }
  if (desc.axis < 0 || desc.is_plane) {
    return;
  }

  if (desc.category == AxisCategory::Translate) {
    RNA_enum_set(gz.ptr,
                 "draw_options",
                 flag_is_set(flags, ToolFlags::Rotate | ToolFlags::Scale) ?
                     0 :
                     ED_GIZMO_ARROW_DRAW_FLAG_STEM);
  }
  const LineRange range = gizmo_line_range(flags, desc.category);
  float4x4 offset = float4x4(gz.matrix_offset);
  offset[3] = float4(float3(offset[2]) * range.start, 1.0f);
  matrix_to_c(gz.matrix_offset, offset);
  RNA_float_set(gz.ptr, "length", range.end - range.start);
  WM_gizmo_set_flag(&gz, WM_GIZMO_DRAW_OFFSET_SCALE, true);
}

static void gizmo_setup_draw_modal(wmGizmo &gz, const GizmoAxis axis, const ToolFlags flags)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (desc.category == AxisCategory::Rotate) {
    if (axis != GizmoAxis::RotT) {
      PropertyRNA *prop = RNA_struct_find_property(gz.ptr, "draw_options");
      const int dial_flag = RNA_property_enum_get(gz.ptr, prop);
      RNA_property_enum_set(gz.ptr, prop, dial_flag | ED_GIZMO_DIAL_DRAW_FLAG_ANGLE_VALUE);
    }
    return;
  }

  if (desc.is_plane) {
    RNA_enum_set(gz.ptr, "draw_options", ED_GIZMO_ARROW_DRAW_FLAG_ORIGIN);
  }
  else if (desc.axis >= 0) {
    const LineRange range = gizmo_line_range(flags, desc.category);
    RNA_float_set(gz.ptr, "length", range.end);
    RNA_enum_set(
        gz.ptr, "draw_options", ED_GIZMO_ARROW_DRAW_FLAG_STEM | ED_GIZMO_ARROW_DRAW_FLAG_ORIGIN);
    WM_gizmo_set_matrix_offset_location(&gz, float3(0.0f));
    WM_gizmo_set_flag(&gz, WM_GIZMO_DRAW_OFFSET_SCALE, false);
  }
  else if (axis == GizmoAxis::ScaleC) {
    RNA_enum_set(gz.ptr, "draw_style", ED_GIZMO_PRIMITIVE_STYLE_CIRCLE);
  }
}

static void gizmo_refresh_from_matrix(wmGizmo &gz,
                                      const GizmoAxis axis,
                                      const ToolFlags flags,
                                      const float4x4 &world_mat,
                                      const std::optional<float3> &scale)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (desc.view_aligned) {
    WM_gizmo_set_matrix_location(&gz, world_mat[3]);
  }
  else {
    matrix_to_c(gz.matrix_basis, world_mat);
  }

  if (!scale.has_value() || desc.category != AxisCategory::Scale) {
    return;
  }
  if (desc.is_plane) {
    const int next_axis = (desc.axis + 1) % 3;
    RNA_float_set(gz.ptr, "length", plane_handle_scale * (*scale)[next_axis]);
  }
  else if (desc.axis >= 0) {
    const LineRange range = gizmo_line_range(flags, desc.category);
    RNA_float_set(gz.ptr, "length", range.end * (*scale)[desc.axis]);
  }
  else {
    WM_gizmo_set_scale(&gz, center_handle_scale * (*scale)[0]);
  }
}

static void gizmogroup_refresh_from_matrix(TransformGizmoGroup &ggd,
                                           const float4x4 &world_mat,
                                           const std::optional<float3> &scale,
                                           const bool ignore_hidden,
                                           const std::optional<GizmoAxis> skip_axis = std::nullopt)
{
  for (const int i : IndexRange(gizmo_axis_count)) {
    const GizmoAxis axis = GizmoAxis(i);
    wmGizmo &gz = *ggd.gizmos[i];
    if ((ignore_hidden && (gz.flag & WM_GIZMO_HIDDEN)) || skip_axis == axis) {
      continue;
    }
    gizmo_refresh_from_matrix(gz, axis, ggd.flags, world_mat, scale);
  }
}

static void gizmogroup_hide_all(TransformGizmoGroup &ggd)
{
  for (wmGizmo *gz : ggd.gizmos) {
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, true);
  }
}

static bool gizmo_is_axis_visible(const ToolFlags flags,
                                  const float3 &idot,
                                  const GizmoAxis axis,
                                  const bool view_aligned)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (view_aligned && desc.hidden_in_view_aligned) {
    return false;
  }

  if (desc.category != AxisCategory::Rotate && desc.axis >= 0) {
    const float idot_axis = desc.is_plane ? (1.0f - idot[desc.axis]) : idot[desc.axis];
    if (idot_axis < axis_fade_ranges[desc.is_plane].min) {
      return false;
    }
  }

  if (!flag_is_set(flags, tool_flag_for_category(desc.category))) {
    return false;
  }

  if (axis == GizmoAxis::ScaleC) {
    return !flag_is_set(flags, ToolFlags::Translate);
  }
  if (desc.is_plane) {
    const ToolFlags suppress = (desc.category == AxisCategory::Translate) ?
                                   ToolFlags::Rotate :
                                   (ToolFlags::Translate | ToolFlags::Rotate);
    return !flag_is_set(flags, suppress);
  }
  return true;
}

static void gizmo_axis_colors_get(const GizmoAxis axis,
                                  const float3 &idot,
                                  const bool dim_scale,
                                  const bool dim_rotate,
                                  float4 &r_color,
                                  float4 &r_color_highlight)
{
  constexpr float alpha = 0.6f;
  constexpr float alpha_highlight = 1.0f;
  float alpha_factor = 1.0f;

  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  if (desc.category == AxisCategory::Rotate) {
    alpha_factor = (axis == GizmoAxis::RotT) ? 0.05f : 1.0f;
  }
  else if (desc.axis >= 0) {
    const AxisFadeRange &range = axis_fade_ranges[desc.is_plane];
    const float idot_axis = desc.is_plane ? (1.0f - idot[desc.axis]) : idot[desc.axis];
    alpha_factor = std::clamp((idot_axis - range.min) / (range.max - range.min), 0.0f, 1.0f);
  }

  if ((dim_scale && desc.category == AxisCategory::Scale) ||
      (dim_rotate && desc.category == AxisCategory::Rotate))
  {
    alpha_factor *= 0.25f;
  }

  static constexpr std::array<int, 3> axis_theme_colors = {TH_AXIS_X, TH_AXIS_Y, TH_AXIS_Z};
  ui::theme::get_color_4fv((desc.axis >= 0) ? axis_theme_colors[desc.axis] : TH_GIZMO_VIEW_ALIGN,
                           r_color);

  r_color_highlight = r_color;
  r_color.w = alpha * alpha_factor;
  r_color_highlight.w = alpha_highlight * alpha_factor;
}

static void gizmo_bind_operator(wmGizmo &gz, const GizmoAxis axis, wmOperatorType *ot)
{
  const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
  PointerRNA *ptr = WM_gizmo_operator_set(&gz, 0, ot, nullptr);
  RNA_enum_set(ptr, "mode", int(desc.mode));
  RNA_int_set(ptr, "axis", std::max<int>(desc.axis, 0));
}

static wmOperatorStatus gizmo_modal(bContext *C,
                                    wmGizmo *widget,
                                    const wmEvent *event,
                                    eWM_GizmoFlagTweak /*tweak_flag*/)
{
  if (ELEM(event->type, TIMER, INBETWEEN_MOUSEMOVE)) {
    return OPERATOR_RUNNING_MODAL;
  }

  ARegion *region = CTX_wm_region(C);
  wmGizmoGroup *group = widget->parent_gzgroup;
  TransformGizmoGroup &ggd = *static_cast<TransformGizmoGroup *>(group->customdata);
  Object *ob = CTX_data_active_object(C);
  if (ob == nullptr || ob->type != OB_MESH) {
    return OPERATOR_RUNNING_MODAL;
  }

  const std::optional<GizmoAxis> active_axis = ggd.modal_active_axis;
  wmGizmoOpElem *gzop = WM_gizmo_operator_get(widget, 0);
  wmOperator *op = (gzop && gzop->type) ?
                       WM_operator_find_modal_by_type(CTX_wm_window(C), gzop->type) :
                       nullptr;

  if (op != nullptr && op->customdata != nullptr && active_axis.has_value()) {
    const TransformModalData &md = *static_cast<const TransformModalData *>(op->customdata);
    const Mesh &mesh = *id_cast<const Mesh *>(ob->data);
    const RegionView3D &rv3d = *static_cast<const RegionView3D *>(region->regiondata);
    const AxisCategory category = gizmo_axis_desc_get(*active_axis).category;

    if (category == AxisCategory::Scale) {
      gizmogroup_refresh_from_matrix(ggd, ggd.world_mat, md.live_scale, true);
    }
    else if (category == AxisCategory::Rotate) {
      ggd.rotation = -md.live_angle;
      RNA_float_set(widget->ptr, "incremental_angle", md.snap_angle_increment);

      ggd.world_mat = calc_gizmo_world_matrix(*ob, mesh, rv3d, md.view_aligned);
      gizmogroup_refresh_from_matrix(ggd, ggd.world_mat, std::nullopt, true, *active_axis);
    }
    else {
      ggd.world_mat = calc_gizmo_world_matrix(*ob, mesh, rv3d, md.view_aligned);
      gizmogroup_refresh_from_matrix(ggd, ggd.world_mat, std::nullopt, true);
    }
    ED_region_tag_redraw_editor_overlays(region);
  }

  return OPERATOR_RUNNING_MODAL;
}

static bool transform_gizmo_poll_base(const bContext *C)
{
  ScrArea *area = CTX_wm_area(C);
  View3D *v3d = area ? area->spacedata.first_as<View3D>() : nullptr;
  if (v3d == nullptr || (v3d->gizmo_flag & (V3D_GIZMO_HIDE | V3D_GIZMO_HIDE_TOOL))) {
    return false;
  }

  Object *ob = CTX_data_active_object(C);
  return ob != nullptr && ob->type == OB_MESH && (ob->mode & OB_MODE_SCULPT) &&
         ob->runtime->sculpt_session != nullptr;
}

static bool gizmo_group_poll(const bContext *C, wmGizmoGroupType *gzgt)
{
  if (!ED_gizmo_poll_or_unlink_delayed_from_tool(C, gzgt)) {
    return false;
  }
  return transform_gizmo_poll_base(C);
}

static void gizmogroup_reset_to_idle(TransformGizmoGroup &ggd, const ToolFlags flags)
{
  ggd.flags = flags;
  ggd.modal_active_axis = std::nullopt;
  ggd.rotation = 0.0f;
  for (const int i : IndexRange(gizmo_axis_count)) {
    const GizmoAxis axis = GizmoAxis(i);
    gizmo_setup_draw_default(*ggd.gizmos[i], axis);
    gizmo_setup_draw_from_tool_flags(*ggd.gizmos[i], axis, ggd.flags);
  }
}

static void gizmo_group_setup(const bContext *C, wmGizmoGroup *gzgroup)
{
  TransformGizmoGroup *ggd = MEM_new<TransformGizmoGroup>(__func__);
  gzgroup->customdata = ggd;

  const wmGizmoType *gzt_arrow = WM_gizmotype_find("GIZMO_GT_arrow_3d", true);
  const wmGizmoType *gzt_dial = WM_gizmotype_find("GIZMO_GT_dial_3d", true);
  const wmGizmoType *gzt_prim = WM_gizmotype_find("GIZMO_GT_primitive_3d", true);
  wmOperatorType *ot_transform = WM_operatortype_find("SCULPT_OT_transform", true);

  wmGizmoPropertyFnParams dial_params{};
  dial_params.value_get_fn = dial_rotation_get;
  dial_params.value_set_fn = dial_rotation_set;
  dial_params.user_data = ggd;

  static constexpr std::array<GizmoAxis, gizmo_axis_count> creation_order = {
      GizmoAxis::RotT,    GizmoAxis::ScaleC,  GizmoAxis::ScaleX,  GizmoAxis::ScaleY,
      GizmoAxis::ScaleZ,  GizmoAxis::ScaleXY, GizmoAxis::ScaleYZ, GizmoAxis::ScaleZX,
      GizmoAxis::RotX,    GizmoAxis::RotY,    GizmoAxis::RotZ,    GizmoAxis::RotC,
      GizmoAxis::TransC,  GizmoAxis::TransX,  GizmoAxis::TransY,  GizmoAxis::TransZ,
      GizmoAxis::TransXY, GizmoAxis::TransYZ, GizmoAxis::TransZX,
  };

  for (const GizmoAxis axis : creation_order) {
    const GizmoAxisDesc &desc = gizmo_axis_desc_get(axis);
    const wmGizmoType *gzt = (desc.category == AxisCategory::Rotate) ? gzt_dial :
                             desc.view_aligned                       ? gzt_prim :
                                                                       gzt_arrow;
    wmGizmo *gz = WM_gizmo_new_ptr(gzt, gzgroup, nullptr);
    if (desc.category == AxisCategory::Rotate) {
      WM_gizmo_target_property_def_func(gz, "offset", &dial_params);
    }
    WM_gizmo_set_fn_custom_modal(gz, gizmo_modal);
    gizmo_bind_operator(*gz, axis, ot_transform);
    (*ggd)[axis] = gz;
  }

  gizmogroup_reset_to_idle(*ggd,
                           effective_tool_flags_get(*CTX_wm_area(C), *CTX_data_tool_settings(C)));
}

static void gizmo_group_refresh(const bContext *C, wmGizmoGroup *gzgroup)
{
  if (WM_gizmo_group_is_modal(gzgroup)) {
    return;
  }

  TransformGizmoGroup &ggd = *static_cast<TransformGizmoGroup *>(gzgroup->customdata);
  Object *ob = CTX_data_active_object(C);
  ARegion *region = CTX_wm_region(C);
  const RegionView3D *rv3d = region ? static_cast<const RegionView3D *>(region->regiondata) :
                                      nullptr;
  if (ob == nullptr || ob->type != OB_MESH || rv3d == nullptr) {
    return;
  }

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const ToolFlags flags = effective_tool_flags_get(*CTX_wm_area(C), ts);
  if (flags != ggd.flags || ggd.modal_active_axis.has_value()) {
    gizmogroup_reset_to_idle(ggd, flags);
  }

  const Mesh &mesh = *id_cast<const Mesh *>(ob->data);
  ggd.world_mat = calc_gizmo_world_matrix(*ob, mesh, *rv3d, is_view_aligned(ts));
  gizmogroup_refresh_from_matrix(ggd, ggd.world_mat, std::nullopt, false);
}

static void gizmo_group_draw_prepare(const bContext *C, wmGizmoGroup *gzgroup)
{
  TransformGizmoGroup &ggd = *static_cast<TransformGizmoGroup *>(gzgroup->customdata);
  ARegion *region = CTX_wm_region(C);
  const RegionView3D &rv3d = *static_cast<const RegionView3D *>(region->regiondata);
  Object *ob = CTX_data_active_object(C);
  if (ob == nullptr || ob->type != OB_MESH) {
    gizmogroup_hide_all(ggd);
    return;
  }

  const bool is_modal = WM_gizmo_group_is_modal(gzgroup);
  if (!is_modal) {
    gizmo_group_refresh(C, gzgroup);
  }

  if (std::abs(ED_view3d_pixel_size(&rv3d, ggd.world_mat[3])) < 5e-7f) {
    if (!is_modal) {
      gizmogroup_hide_all(ggd);
    }
    return;
  }

  const float3 view_vec = point_to_view_dir(rv3d, float3(ggd.world_mat[3]));
  const float3 idot(1.0f - std::abs(math::dot(view_vec, float3(ggd.world_mat[0]))),
                    1.0f - std::abs(math::dot(view_vec, float3(ggd.world_mat[1]))),
                    1.0f - std::abs(math::dot(view_vec, float3(ggd.world_mat[2]))));

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const bool gizmo_only_flag = (ts.transform_flag & SCE_XFORM_SCULPT_PIVOT) != 0;
  const bool view_aligned = is_view_aligned(ts);
  const bool is_modal_rotate = is_modal && ggd.modal_active_axis.has_value() &&
                               gizmo_axis_desc_get(*ggd.modal_active_axis).category ==
                                   AxisCategory::Rotate;

  for (const int i : IndexRange(gizmo_axis_count)) {
    const GizmoAxis axis = GizmoAxis(i);
    wmGizmo *gz = ggd.gizmos[i];
    if (is_modal) {
      if (gz->flag & WM_GIZMO_HIDDEN) {
        continue;
      }
    }
    else {
      const bool visible = gizmo_is_axis_visible(ggd.flags, idot, axis, view_aligned);
      WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, !visible);
      if (!visible) {
        continue;
      }

      if (gizmo_axis_desc_get(axis).view_aligned) {
        WM_gizmo_set_matrix_rotation_from_z_axis(gz, rv3d.viewinv[2]);
      }
      else if (axis == GizmoAxis::RotZ) {
        RNA_enum_set(gz->ptr,
                     "draw_options",
                     view_aligned ? ED_GIZMO_DIAL_DRAW_FLAG_NOP : ED_GIZMO_DIAL_DRAW_FLAG_CLIP);
      }
    }

    float4 color;
    float4 color_hi;
    gizmo_axis_colors_get(
        axis, idot, gizmo_only_flag, gizmo_only_flag && view_aligned, color, color_hi);

    if (is_modal_rotate && axis != *ggd.modal_active_axis) {
      float dim_factor = 0.4f;
      if (*ggd.modal_active_axis == GizmoAxis::RotT) {
        if (ELEM(axis, GizmoAxis::RotX, GizmoAxis::RotY, GizmoAxis::RotZ)) {
          dim_factor = 0.85f;
        }
        else if (ELEM(axis, GizmoAxis::TransX, GizmoAxis::TransY, GizmoAxis::TransZ)) {
          dim_factor = 0.65f;
        }
        else {
          dim_factor = 0.35f;
        }
      }
      color.w *= dim_factor;
      color_hi.w *= dim_factor;
    }

    WM_gizmo_set_color(gz, color);
    WM_gizmo_set_color_highlight(gz, color_hi);
  }
}

static void gizmo_group_invoke_prepare(const bContext *C,
                                       wmGizmoGroup *group,
                                       wmGizmo *gz,
                                       const wmEvent *event)
{
  TransformGizmoGroup &ggd = *static_cast<TransformGizmoGroup *>(group->customdata);
  const ARegion &region = *CTX_wm_region(C);
  const RegionView3D &rv3d = *static_cast<const RegionView3D *>(region.regiondata);
  const std::optional<GizmoAxis> active_axis = find_gizmo_axis(ggd, gz);
  if (!active_axis.has_value()) {
    return;
  }

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const bool gizmo_only = is_gizmo_only_event(ts, event);
  const bool view_aligned = is_view_aligned(ts);
  const GizmoAxisDesc &active_desc = gizmo_axis_desc_get(*active_axis);
  if (is_gizmo_only_noop(active_desc.category, gizmo_only, view_aligned)) {
    return;
  }

  ggd.modal_active_axis = active_axis;
  ggd.rotation = 0.0f;

  gizmogroup_hide_all(ggd);
  WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, false);
  gizmo_refresh_from_matrix(*gz, *active_axis, ggd.flags, ggd.world_mat, std::nullopt);

  if (active_desc.view_aligned) {
    WM_gizmo_set_matrix_rotation_from_z_axis(gz, rv3d.viewinv[2]);
  }

  gizmo_setup_draw_modal(*gz, *active_axis, ggd.flags);

  auto show_ref_gizmo = [&](const GizmoAxis axis, const bool apply_flags = true) -> wmGizmo * {
    if (view_aligned && gizmo_axis_desc_get(axis).hidden_in_view_aligned) {
      return nullptr;
    }
    wmGizmo &ref_gz = *ggd[axis];
    WM_gizmo_set_flag(&ref_gz, WM_GIZMO_HIDDEN, false);
    gizmo_setup_draw_default(ref_gz, axis);
    if (apply_flags) {
      gizmo_setup_draw_from_tool_flags(ref_gz, axis, ggd.flags);
    }
    gizmo_refresh_from_matrix(ref_gz, axis, ggd.flags, ggd.world_mat, std::nullopt);
    return &ref_gz;
  };

  if (active_desc.category == AxisCategory::Translate) {
    for (const GizmoAxis axis : {GizmoAxis::TransX, GizmoAxis::TransY, GizmoAxis::TransZ}) {
      if (axis == *active_axis) {
        continue;
      }
      if (wmGizmo *ref_gz = show_ref_gizmo(axis)) {
        RNA_enum_set(ref_gz->ptr, "draw_options", ED_GIZMO_ARROW_DRAW_FLAG_STEM);
      }
    }
  }
  else if (active_desc.category == AxisCategory::Rotate) {
    if (*active_axis != GizmoAxis::RotT) {
      const float2 mval(float(event->mval[0]), float(event->mval[1]));
      const float4x4 basis = float4x4(gz->matrix_basis);
      const float4x4 offset = float4x4(gz->matrix_offset);
      const float3 dial_axis = float3((float3x3(basis) * float3x3(offset))[2]);

      const float4x4 dial_world = calc_dial_matrix_basis(
          region, dial_axis, float3(basis[3]), mval);
      const float3x3 local_offset = math::invert(float3x3(basis)) * float3x3(dial_world);
      matrix_to_c(gz->matrix_offset, float4x4(local_offset));
    }

    for (const GizmoAxis axis : {GizmoAxis::RotX, GizmoAxis::RotY, GizmoAxis::RotZ}) {
      if (axis == *active_axis) {
        continue;
      }
      if (wmGizmo *ref_gz = show_ref_gizmo(axis);
          ref_gz && view_aligned && axis == GizmoAxis::RotZ)
      {
        RNA_enum_set(ref_gz->ptr, "draw_options", ED_GIZMO_DIAL_DRAW_FLAG_NOP);
      }
    }

    if (*active_axis == GizmoAxis::RotT) {
      if (wmGizmo *rot_c = show_ref_gizmo(GizmoAxis::RotC)) {
        WM_gizmo_set_matrix_rotation_from_z_axis(rot_c, rv3d.viewinv[2]);
      }
    }

    const bool has_translate = flag_is_set(ggd.flags, ToolFlags::Translate);
    for (const GizmoAxis axis : {GizmoAxis::TransX, GizmoAxis::TransY, GizmoAxis::TransZ}) {
      wmGizmo *ref_gz = show_ref_gizmo(axis, has_translate);
      if (ref_gz && !has_translate) {
        WM_gizmo_set_matrix_offset_location(ref_gz, float3(0.0f));
        WM_gizmo_set_flag(ref_gz, WM_GIZMO_DRAW_OFFSET_SCALE, false);
        RNA_float_set(ref_gz->ptr, "length", 0.7f);
        RNA_enum_set(ref_gz->ptr, "draw_options", ED_GIZMO_ARROW_DRAW_FLAG_STEM);
        WM_gizmo_set_line_width(ref_gz, 1.5f);
      }
    }

    if (flag_is_set(ggd.flags, ToolFlags::Scale) && !gizmo_only) {
      for (const GizmoAxis axis : {GizmoAxis::ScaleX, GizmoAxis::ScaleY, GizmoAxis::ScaleZ}) {
        show_ref_gizmo(axis);
      }
    }
  }
}

static void gizmo_group_message_subscribe(const bContext *C, wmGizmoGroup *group, wmMsgBus *mbus)
{
  ARegion *region = CTX_wm_region(C);

  wmMsgSubscribeValue msg_sub_value_gz_tag_refresh{};
  msg_sub_value_gz_tag_refresh.owner = region;
  msg_sub_value_gz_tag_refresh.user_data = group->parent_gzmap;
  msg_sub_value_gz_tag_refresh.notify = WM_gizmo_do_msg_notify_tag_refresh;

  WM_msg_subscribe_rna_anon_prop(
      mbus, ToolSettings, use_transform_data_pivot, &msg_sub_value_gz_tag_refresh);
  WM_msg_subscribe_rna_anon_prop(
      mbus, Sculpt, use_transform_align_view, &msg_sub_value_gz_tag_refresh);
  WM_msg_subscribe_rna_anon_prop(mbus, Mesh, sculpt_pivot_position, &msg_sub_value_gz_tag_refresh);
  WM_msg_subscribe_rna_anon_prop(mbus, Mesh, sculpt_pivot_rotation, &msg_sub_value_gz_tag_refresh);
  WM_msg_subscribe_rna_anon_prop(mbus, Window, view_layer, &msg_sub_value_gz_tag_refresh);
}

void SCULPT_GGT_transform(wmGizmoGroupType *group_type)
{
  group_type->name = "Sculpt Transform Gizmo";
  group_type->idname = "SCULPT_GGT_transform";

  group_type->flag = WM_GIZMOGROUPTYPE_3D | WM_GIZMOGROUPTYPE_DELAY_REFRESH_FOR_TWEAK |
                     WM_GIZMOGROUPTYPE_DRAW_MODAL_ALL;

  group_type->gzmap_params.spaceid = SPACE_VIEW3D;
  group_type->gzmap_params.regionid = RGN_TYPE_WINDOW;

  group_type->poll = gizmo_group_poll;
  group_type->setup = gizmo_group_setup;
  group_type->setup_keymap = WM_gizmogroup_setup_keymap_generic_maybe_drag;
  group_type->refresh = gizmo_group_refresh;
  group_type->message_subscribe = gizmo_group_message_subscribe;
  group_type->draw_prepare = gizmo_group_draw_prepare;
  group_type->invoke_prepare = gizmo_group_invoke_prepare;
}

enum class PillSlot : int8_t {
  Left = 0,
  Middle = 1,
  Right = 2,
};

struct IconButtonGizmo {
  wmGizmo gizmo;
  int icon = ICON_NONE;
  bool is_active = false;
  bool pending_hover_check = false;
  PillSlot slot = PillSlot::Middle;
};

enum class HeaderAction : int8_t {
  ResetRotation = 0,
  PivotOrigin = 1,
  PivotUnmasked = 2,
};

static_assert(int(HeaderAction::ResetRotation) == int(HeaderButton::ResetRotation));
static_assert(int(HeaderAction::PivotOrigin) == int(HeaderButton::PivotOrigin));
static_assert(int(HeaderAction::PivotUnmasked) == int(HeaderButton::PivotUnmasked));

static const EnumPropertyItem prop_header_actions[] = {
    {int(HeaderAction::ResetRotation), "RESET_ROTATION", 0, "Reset Rotation", ""},
    {int(HeaderAction::PivotOrigin), "PIVOT_ORIGIN", 0, "Pivot to Origin", ""},
    {int(HeaderAction::PivotUnmasked), "PIVOT_UNMASKED", 0, "Pivot to Unmasked Center", ""},
    {0, nullptr, 0, nullptr, nullptr},
};

static float4 uchar_rgba_to_float4(const uchar col[4])
{
  return float4(col[0], col[1], col[2], col[3]) / 255.0f;
}

static bool icon_button_contains(const wmGizmo &gz, const int mval[2])
{
  const float dx = float(mval[0]) - gz.matrix_basis[3][0];
  const float dy = float(mval[1]) - gz.matrix_basis[3][1];
  const float half_w = header_icon_spacing_px * 0.5f * UI_SCALE_FAC;
  const float half_h = header_pill_height_px * 0.5f * UI_SCALE_FAC;
  return std::abs(dx) <= half_w && std::abs(dy) <= half_h;
}

static bool icon_button_cursor_inside(const bContext *C, const wmGizmo &gz)
{
  const wmWindow *win = CTX_wm_window(C);
  const ARegion *region = CTX_wm_region(C);
  if (win == nullptr || win->runtime == nullptr || win->runtime->eventstate == nullptr ||
      region == nullptr)
  {
    return false;
  }
  const int mval[2] = {
      win->runtime->eventstate->xy[0] - region->winrct.xmin,
      win->runtime->eventstate->xy[1] - region->winrct.ymin,
  };
  return icon_button_contains(gz, mval);
}

static int icon_button_test_select(bContext * /*C*/, wmGizmo *gz, const int mval[2])
{
  return icon_button_contains(*gz, mval) ? 0 : -1;
}

static void icon_button_draw(const bContext *C, wmGizmo *gz)
{
  IconButtonGizmo *btn = reinterpret_cast<IconButtonGizmo *>(gz);
  if (btn->icon == ICON_NONE) {
    return;
  }

  const float cx = gz->matrix_basis[3][0];
  const float cy = gz->matrix_basis[3][1];
  const bool is_highlight = (gz->state & WM_GIZMO_STATE_HIGHLIGHT) != 0;
  const bool is_modal = (gz->state & WM_GIZMO_STATE_MODAL) != 0;
  const bool is_pressed = is_modal && icon_button_cursor_inside(C, *gz);

  bool is_hover = is_modal ? is_pressed : is_highlight;
  if (is_highlight) {
    btn->pending_hover_check = false;
  }
  else if (!is_modal && btn->pending_hover_check) {
    is_hover = icon_button_cursor_inside(C, *gz);
    if (!is_hover) {
      btn->pending_hover_check = false;
    }
  }

  if (is_hover || btn->is_active) {
    const float outline_w = U.pixelsize;
    const float half_h = header_pill_height_px * 0.5f * UI_SCALE_FAC - outline_w;
    const float half_spacing = header_icon_spacing_px * 0.5f * UI_SCALE_FAC;
    const float inner_rad = std::max(header_pill_radius_px * UI_SCALE_FAC - outline_w, 0.0f);

    float xmin = cx - half_spacing;
    float xmax = cx + half_spacing;
    int corners = ui::CNR_NONE;
    float rad = 0.0f;
    if (btn->slot == PillSlot::Left) {
      xmin += outline_w;
      corners = ui::CNR_TOP_LEFT | ui::CNR_BOTTOM_LEFT;
      rad = inner_rad;
    }
    else if (btn->slot == PillSlot::Right) {
      xmax -= outline_w;
      corners = ui::CNR_TOP_RIGHT | ui::CNR_BOTTOM_RIGHT;
      rad = inner_rad;
    }

    const rctf hl_rect = {xmin, xmax, cy - half_h, cy + half_h};
    float4 hl_color;
    if (btn->is_active) {
      const bTheme *btheme = ui::theme::theme_get();
      hl_color = uchar_rgba_to_float4(btheme->tui.wcol_toggle.inner_sel);
      if (is_hover) {
        hl_color = math::interpolate(hl_color, float4(1.0f), 0.12f);
      }
      hl_color.w = is_hover ? 0.95f : 0.85f;
    }
    else {
      ui::theme::get_color_4fv(TH_TEXT_HI, hl_color);
      hl_color.w = 0.14f;
    }
    ui::draw_roundbox_corner_set(corners);
    ui::draw_roundbox_4fv_ex(&hl_rect, hl_color, nullptr, 1.0f, nullptr, 0.0f, rad);
  }

  const float *color = is_hover ? gz->color_hi : gz->color;
  const float size = gz->scale_final * 2.0f * (is_pressed ? 0.90f : 1.0f);
  const float y_offset = is_pressed ? -std::round(U.pixelsize) : 0.0f;
  const float x = std::round(cx - size * 0.5f);
  const float y = std::round(cy - size * 0.5f) + y_offset;

  GPU_blend(GPU_BLEND_ALPHA);
  BLF_draw_svg_icon(uint(btn->icon), x, y, size, color, 0.0f, false, nullptr);
  GPU_blend(GPU_BLEND_NONE);
}

static int icon_button_cursor_get(wmGizmo * /*gz*/)
{
  return WM_CURSOR_DEFAULT;
}

void SCULPT_GT_transform_icon_button(wmGizmoType *gzt)
{
  gzt->idname = "SCULPT_GT_transform_icon_button";
  gzt->draw = icon_button_draw;
  gzt->test_select = icon_button_test_select;
  gzt->cursor_get = icon_button_cursor_get;
  gzt->struct_size = sizeof(IconButtonGizmo);
}

struct TransformHeaderGizmoGroup {
  std::array<wmGizmo *, header_button_count> buttons = {};

  wmGizmo *&operator[](const HeaderButton button)
  {
    return buttons[int(button)];
  }
  wmGizmo *operator[](const HeaderButton button) const
  {
    return buttons[int(button)];
  }
};

static void header_hide_all(TransformHeaderGizmoGroup &ggd)
{
  for (wmGizmo *gz : ggd.buttons) {
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, true);
  }
}

static bool header_poll(const bContext *C, wmGizmoGroupType * /*group_type*/)
{
  if (!transform_gizmo_poll_base(C)) {
    return false;
  }

  ScrArea *area = CTX_wm_area(C);
  const bToolRef *tref = area->runtime.tool;
  return tref != nullptr && tref->runtime != nullptr &&
         STREQ(tref->runtime->gizmo_group, "SCULPT_GGT_transform");
}

static void header_setup(const bContext * /*C*/, wmGizmoGroup *gzgroup)
{
  TransformHeaderGizmoGroup *ggd = MEM_new<TransformHeaderGizmoGroup>(__func__);
  gzgroup->customdata = ggd;

  const wmGizmoType *gzt_icon = WM_gizmotype_find("SCULPT_GT_transform_icon_button", true);

  auto new_button = [&](const HeaderButton btn, const int icon, const PillSlot slot) -> wmGizmo * {
    wmGizmo *gz = WM_gizmo_new_ptr(gzt_icon, gzgroup, nullptr);
    auto *icon_btn = reinterpret_cast<IconButtonGizmo *>(gz);
    icon_btn->icon = icon;
    icon_btn->slot = slot;
    WM_gizmo_set_flag(gz, WM_GIZMO_DRAW_MODAL, true);
    WM_gizmo_set_scale(gz, header_icon_size_px * 0.5f);
    (*ggd)[btn] = gz;
    return gz;
  };

  wmGizmo *gz_reset_rot = new_button(
      HeaderButton::ResetRotation, ICON_FILE_REFRESH, PillSlot::Left);
  wmGizmo *gz_pivot_origin = new_button(
      HeaderButton::PivotOrigin, ICON_OBJECT_ORIGIN, PillSlot::Middle);
  wmGizmo *gz_pivot_unmasked = new_button(
      HeaderButton::PivotUnmasked, ICON_PIVOT_BOUNDBOX, PillSlot::Middle);
  wmGizmo *gz_lock = new_button(HeaderButton::GizmoLock, ICON_UNLOCKED, PillSlot::Middle);
  wmGizmo *gz_align_view = new_button(
      HeaderButton::AlignToView, ICON_ORIENTATION_VIEW, PillSlot::Right);

  if (wmOperatorType *ot_toggle = WM_operatortype_find("SCULPT_OT_transform_toggle", true)) {
    PointerRNA *ptr_lock = WM_gizmo_operator_set(gz_lock, 0, ot_toggle, nullptr);
    RNA_enum_set(ptr_lock, "toggle", int(undo::TransformToggle::PivotOnly));

    PointerRNA *ptr_view = WM_gizmo_operator_set(gz_align_view, 0, ot_toggle, nullptr);
    RNA_enum_set(ptr_view, "toggle", int(undo::TransformToggle::AlignToView));
  }
  if (wmOperatorType *ot_action = WM_operatortype_find("SCULPT_OT_transform_header_action", true))
  {
    PointerRNA *ptr_reset = WM_gizmo_operator_set(gz_reset_rot, 0, ot_action, nullptr);
    RNA_enum_set(ptr_reset, "action", int(HeaderAction::ResetRotation));

    PointerRNA *ptr_unmasked = WM_gizmo_operator_set(gz_pivot_unmasked, 0, ot_action, nullptr);
    RNA_enum_set(ptr_unmasked, "action", int(HeaderAction::PivotUnmasked));

    PointerRNA *ptr_origin = WM_gizmo_operator_set(gz_pivot_origin, 0, ot_action, nullptr);
    RNA_enum_set(ptr_origin, "action", int(HeaderAction::PivotOrigin));
  }
}

static void header_draw_prepare(const bContext *C, wmGizmoGroup *group)
{
  TransformHeaderGizmoGroup &ggd = *static_cast<TransformHeaderGizmoGroup *>(group->customdata);
  Object *ob = CTX_data_active_object(C);
  ARegion *region = CTX_wm_region(C);
  const RegionView3D *rv3d = region ? static_cast<const RegionView3D *>(region->regiondata) :
                                      nullptr;
  if (ob == nullptr || ob->type != OB_MESH || region == nullptr || rv3d == nullptr) {
    header_hide_all(ggd);
    return;
  }

  wmGizmoGroup *xform_gzgroup = WM_gizmomap_group_find(group->parent_gzmap,
                                                       "SCULPT_GGT_transform");
  if (xform_gzgroup != nullptr && WM_gizmo_group_is_modal(xform_gzgroup)) {
    header_hide_all(ggd);
    return;
  }

  const Mesh &mesh = *id_cast<const Mesh *>(ob->data);
  const float3 pivot_world = math::transform_point(ob->object_to_world(),
                                                   bke::paint::pivot_pos_get(mesh));
  if (std::abs(ED_view3d_pixel_size(rv3d, pivot_world)) < 5e-7f) {
    header_hide_all(ggd);
    return;
  }

  float2 pivot_2d;
  if (ED_view3d_project_float_global(region, pivot_world, pivot_2d, V3D_PROJ_TEST_CLIP_NEAR) !=
      V3D_PROJ_RET_OK)
  {
    header_hide_all(ggd);
    return;
  }

  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const ToolFlags flags = tool_flags_get(CTX_wm_area(C));
  const float top_extent = (flag_is_set(flags, ToolFlags::Translate) &&
                            flag_is_set(flags, ToolFlags::Rotate)) ?
                               1.6f :
                               1.25f;
  const float vertical_offset_px = (top_extent * float(U.gizmo_size) + header_icon_margin_px +
                                    header_pill_height_px * 0.5f) *
                                   UI_SCALE_FAC;
  const float spacing_px = header_icon_spacing_px * UI_SCALE_FAC;
  const float half_gap_px = header_group_gap_px * 0.5f * UI_SCALE_FAC;

  const bool gizmo_only_flag = (ts.transform_flag & SCE_XFORM_SCULPT_PIVOT) != 0;
  const bool view_aligned = is_view_aligned(ts);

  float4 color_normal;
  ui::theme::get_color_4fv(TH_TEXT, color_normal);
  color_normal.w = 0.9f;

  float4 color_normal_hi;
  ui::theme::get_color_4fv(TH_TEXT_HI, color_normal_hi);
  color_normal_hi.w = 1.0f;

  const bTheme *btheme = ui::theme::theme_get();
  float4 color_active = uchar_rgba_to_float4(btheme->tui.wcol_toggle.text_sel);
  color_active.w = 1.0f;

  auto place_button = [&](const HeaderButton btn,
                          const float slot_x,
                          const float group_offset_px,
                          const bool is_active) {
    wmGizmo *gz = ggd[btn];
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, false);
    reinterpret_cast<IconButtonGizmo *>(gz)->is_active = is_active;
    gz->matrix_basis[3][0] = std::round(pivot_2d.x + slot_x * spacing_px + group_offset_px);
    gz->matrix_basis[3][1] = std::round(pivot_2d.y + vertical_offset_px);
    WM_gizmo_set_color(gz, is_active ? color_active : color_normal);
    WM_gizmo_set_color_highlight(gz, is_active ? color_active : color_normal_hi);
  };

  reinterpret_cast<IconButtonGizmo *>(ggd[HeaderButton::GizmoLock])->icon = gizmo_only_flag ?
                                                                                ICON_LOCKED :
                                                                                ICON_UNLOCKED;

  place_button(HeaderButton::ResetRotation, -2.0f, -half_gap_px, false);
  place_button(HeaderButton::PivotOrigin, -1.0f, -half_gap_px, false);
  place_button(HeaderButton::PivotUnmasked, 0.0f, -half_gap_px, false);
  place_button(HeaderButton::GizmoLock, 1.0f, half_gap_px, gizmo_only_flag);
  place_button(HeaderButton::AlignToView, 2.0f, half_gap_px, view_aligned);
}

static void header_draw_background(const bContext * /*C*/, wmGizmoGroup *group)
{
  const TransformHeaderGizmoGroup &ggd = *static_cast<const TransformHeaderGizmoGroup *>(
      group->customdata);

  const wmGizmo *gz_first = ggd.buttons.front();
  const wmGizmo *gz_last = ggd.buttons.back();
  if (gz_first->flag & WM_GIZMO_HIDDEN) {
    return;
  }

  const float min_x = gz_first->matrix_basis[3][0];
  const float max_x = gz_last->matrix_basis[3][0];
  const float center_y = gz_first->matrix_basis[3][1];

  const float half_h = header_pill_height_px * 0.5f * UI_SCALE_FAC;
  const float half_spacing = header_icon_spacing_px * 0.5f * UI_SCALE_FAC;
  const float pill_rad = header_pill_radius_px * UI_SCALE_FAC;
  const rctf pill_rect = {
      min_x - half_spacing,
      max_x + half_spacing,
      center_y - half_h,
      center_y + half_h,
  };

  float4 bg_color;
  ui::theme::get_color_4fv(TH_HEADER, bg_color);
  bg_color.w = 0.72f;

  float4 text_color;
  ui::theme::get_color_4fv(TH_TEXT, text_color);
  float4 outline_color = math::interpolate(bg_color, text_color, 0.18f);
  outline_color.w = 0.45f;

  ui::draw_roundbox_corner_set(ui::CNR_ALL);
  ui::draw_roundbox_4fv_ex(
      &pill_rect, bg_color, nullptr, 1.0f, outline_color, U.pixelsize, pill_rad);

  const wmGizmo *gz_unmasked = ggd[HeaderButton::PivotUnmasked];
  const wmGizmo *gz_lock = ggd[HeaderButton::GizmoLock];
  const float div_w = std::max(std::round(U.pixelsize), 1.0f);
  const float div_xmin = std::round(
      (gz_unmasked->matrix_basis[3][0] + gz_lock->matrix_basis[3][0]) * 0.5f - div_w * 0.5f);
  const float div_inset = 8.0f * UI_SCALE_FAC;
  float4 div_color = text_color;
  div_color.w = 0.16f;

  const rctf div_rect = {
      div_xmin,
      div_xmin + div_w,
      center_y - half_h + div_inset,
      center_y + half_h - div_inset,
  };
  ui::draw_roundbox_corner_set(ui::CNR_NONE);
  ui::draw_roundbox_4fv_ex(&div_rect, div_color, nullptr, 1.0f, nullptr, 0.0f, 0.0f);
}

struct HeaderActionDef {
  const char *op_idname;
  const char *mode_id;
};

static constexpr std::array<HeaderActionDef, 3> header_action_defs = {{
    {"SCULPT_OT_reset_transform_gizmo", "ROTATION"},
    {"SCULPT_OT_set_pivot_position", "ORIGIN"},
    {"SCULPT_OT_set_pivot_position", "UNMASKED"},
}};

static const HeaderActionDef *header_action_def_get(const HeaderAction action)
{
  const int idx = int(action);
  if (idx < 0 || idx >= int(header_action_defs.size())) {
    return nullptr;
  }
  return &header_action_defs[idx];
}

static bool header_action_create_props(bContext *C,
                                       const HeaderAction action,
                                       wmOperatorType *&r_ot,
                                       PointerRNA &r_ptr)
{
  const HeaderActionDef *def = header_action_def_get(action);
  r_ot = def ? WM_operatortype_find(def->op_idname, true) : nullptr;
  if (r_ot == nullptr) {
    return false;
  }
  r_ptr = WM_operator_properties_create_ptr(r_ot);
  if (def->mode_id != nullptr) {
    RNA_enum_set_identifier(C, &r_ptr, "mode", def->mode_id);
  }
  return true;
}

static IconButtonGizmo *find_header_button_for_action(const bContext *C, const HeaderAction action)
{
  if (header_action_def_get(action) == nullptr) {
    return nullptr;
  }
  ARegion *region = CTX_wm_region(C);
  wmGizmoMap *gzmap = (region && region->runtime) ? region->runtime->gizmo_map : nullptr;
  wmGizmoGroup *group = gzmap ? WM_gizmomap_group_find(gzmap, "SCULPT_GGT_transform_header") :
                                nullptr;
  if (group == nullptr || group->customdata == nullptr) {
    return nullptr;
  }
  const auto &ggd = *static_cast<const TransformHeaderGizmoGroup *>(group->customdata);
  return reinterpret_cast<IconButtonGizmo *>(ggd[HeaderButton(action)]);
}

struct HeaderActionModalData {
  HeaderAction action = HeaderAction::ResetRotation;
  int init_event = LEFTMOUSE;
  bool is_inside = true;
};

static void header_action_cancel(bContext *C, wmOperator *op)
{
  HeaderActionModalData *md = static_cast<HeaderActionModalData *>(op->customdata);
  if (md == nullptr) {
    return;
  }
  if (md->is_inside) {
    if (IconButtonGizmo *btn = find_header_button_for_action(C, md->action)) {
      btn->pending_hover_check = true;
    }
  }
  if (ARegion *region = CTX_wm_region(C)) {
    ED_region_tag_redraw_editor_overlays(region);
  }
  MEM_delete(md);
  op->customdata = nullptr;
}

static wmOperatorStatus header_action_invoke(bContext *C, wmOperator *op, const wmEvent *event)
{
  const HeaderAction action = HeaderAction(RNA_enum_get(op->ptr, "action"));
  IconButtonGizmo *btn = find_header_button_for_action(C, action);
  if (btn == nullptr) {
    return OPERATOR_CANCELLED;
  }

  HeaderActionModalData *md = MEM_new<HeaderActionModalData>(__func__);
  md->action = action;
  md->init_event = event->type;
  md->is_inside = icon_button_contains(btn->gizmo, event->mval);

  op->customdata = md;
  if (ARegion *region = CTX_wm_region(C)) {
    ED_region_tag_redraw_editor_overlays(region);
  }
  WM_event_add_modal_handler(C, op);
  return OPERATOR_RUNNING_MODAL;
}

static wmOperatorStatus header_action_modal(bContext *C, wmOperator *op, const wmEvent *event)
{
  HeaderActionModalData *md = static_cast<HeaderActionModalData *>(op->customdata);
  if (md == nullptr) {
    return OPERATOR_CANCELLED;
  }

  if ((event->type == EVT_ESCKEY && event->val == KM_PRESS) ||
      (event->type == RIGHTMOUSE && event->val == KM_PRESS))
  {
    header_action_cancel(C, op);
    return OPERATOR_CANCELLED;
  }

  IconButtonGizmo *btn = find_header_button_for_action(C, md->action);

  if (event->type == MOUSEMOVE) {
    const bool is_inside = (btn != nullptr) && icon_button_contains(btn->gizmo, event->mval);
    if (is_inside != md->is_inside) {
      md->is_inside = is_inside;
      if (ARegion *region = CTX_wm_region(C)) {
        ED_region_tag_redraw_editor_overlays(region);
      }
    }
    return OPERATOR_RUNNING_MODAL;
  }

  if (event->type == md->init_event && event->val == KM_RELEASE) {
    const HeaderAction action = md->action;
    const bool is_inside = (btn != nullptr) && icon_button_contains(btn->gizmo, event->mval);
    MEM_delete(md);
    op->customdata = nullptr;

    if (!is_inside) {
      if (ARegion *region = CTX_wm_region(C)) {
        ED_region_tag_redraw_editor_overlays(region);
      }
      return OPERATOR_CANCELLED;
    }

    wmOperatorType *target_ot = nullptr;
    PointerRNA target_ptr;
    if (header_action_create_props(C, action, target_ot, target_ptr)) {
      const wmOperatorStatus retval = WM_operator_name_call_ptr(
          C, target_ot, wm::OpCallContext::ExecDefault, &target_ptr, nullptr);
      WM_operator_properties_free(&target_ptr);

      if ((retval & OPERATOR_FINISHED) != 0) {
        if (IconButtonGizmo *release_btn = find_header_button_for_action(C, action)) {
          release_btn->pending_hover_check = true;
        }
      }
    }

    if (ARegion *region = CTX_wm_region(C)) {
      ED_region_tag_redraw_editor_overlays(region);
    }
    return OPERATOR_FINISHED;
  }

  return OPERATOR_RUNNING_MODAL;
}

static std::string header_action_get_description(bContext *C,
                                                 wmOperatorType * /*ot*/,
                                                 PointerRNA *ptr)
{
  const HeaderAction action = HeaderAction(RNA_enum_get(ptr, "action"));
  wmOperatorType *target_ot = nullptr;
  PointerRNA target_ptr;
  if (!header_action_create_props(C, action, target_ot, target_ptr)) {
    return "";
  }
  const std::string desc = WM_operatortype_description_or_name(C, target_ot, &target_ptr);
  WM_operator_properties_free(&target_ptr);
  return desc;
}

static const EnumPropertyItem prop_transform_toggles[] = {
    {int(undo::TransformToggle::PivotOnly),
     "PIVOT_ONLY",
     0,
     "Transform Pivot",
     "Transform the pivot, leaving the shape in place"},
    {int(undo::TransformToggle::AlignToView),
     "ALIGN_TO_VIEW",
     0,
     "Align to View",
     "Align the transform gizmo to the view orientation"},
    {0, nullptr, 0, nullptr, nullptr},
};

static wmOperatorStatus transform_toggle_exec(bContext *C, wmOperator *op)
{
  Object *ob = CTX_data_active_object(C);
  Scene *scene = CTX_data_scene(C);
  if (ob == nullptr || scene == nullptr) {
    return OPERATOR_CANCELLED;
  }

  const undo::TransformToggle toggle = undo::TransformToggle(RNA_enum_get(op->ptr, "toggle"));
  const std::optional<bool> before = undo::transform_toggle_get(*scene, toggle);
  if (!before.has_value()) {
    return OPERATOR_CANCELLED;
  }

  const bool after = !(*before);
  undo::transform_toggle_apply(C, *scene, toggle, after);
  undo::push_transform_toggle(*ob, *scene, toggle, *before, after);
  return OPERATOR_FINISHED;
}

static std::string transform_toggle_get_description(bContext * /*C*/,
                                                    wmOperatorType * /*ot*/,
                                                    PointerRNA *ptr)
{
  const undo::TransformToggle toggle = undo::TransformToggle(RNA_enum_get(ptr, "toggle"));
  for (const EnumPropertyItem *item = prop_transform_toggles; item->identifier != nullptr; item++)
  {
    if (item->value == int(toggle)) {
      return TIP_(item->description);
    }
  }
  return "";
}

void SCULPT_OT_transform_toggle(wmOperatorType *ot)
{
  ot->name = "Sculpt Transform Toggle";
  ot->idname = "SCULPT_OT_transform_toggle";
  ot->description = "Toggle a transform gizmo option";

  ot->exec = transform_toggle_exec;
  ot->poll = sculpt_mode_poll_view3d;
  ot->get_description = transform_toggle_get_description;

  ot->flag = OPTYPE_INTERNAL;

  RNA_def_enum(ot->srna,
               "toggle",
               prop_transform_toggles,
               int(undo::TransformToggle::PivotOnly),
               "Toggle",
               "Option to toggle");
}

void SCULPT_OT_transform_header_action(wmOperatorType *ot)
{
  ot->name = "Sculpt Transform Header Action";
  ot->idname = "SCULPT_OT_transform_header_action";
  ot->description = "Run a transform header action";

  ot->invoke = header_action_invoke;
  ot->modal = header_action_modal;
  ot->cancel = header_action_cancel;
  ot->poll = sculpt_mode_poll_view3d;
  ot->get_description = header_action_get_description;

  ot->flag = OPTYPE_INTERNAL;

  RNA_def_enum(ot->srna,
               "action",
               prop_header_actions,
               int(HeaderAction::ResetRotation),
               "Action",
               "Header action to execute");
}

void SCULPT_GGT_transform_header(wmGizmoGroupType *gzgt)
{
  gzgt->name = "Sculpt Transform Header";
  gzgt->idname = "SCULPT_GGT_transform_header";

  gzgt->flag = WM_GIZMOGROUPTYPE_PERSISTENT | WM_GIZMOGROUPTYPE_SCALE;

  gzgt->gzmap_params.spaceid = SPACE_VIEW3D;
  gzgt->gzmap_params.regionid = RGN_TYPE_WINDOW;

  gzgt->poll = header_poll;
  gzgt->setup = header_setup;
  gzgt->setup_keymap = WM_gizmogroup_setup_keymap_generic;
  gzgt->draw_prepare = header_draw_prepare;
  gzgt->draw_background = header_draw_background;
  gzgt->message_subscribe = gizmo_group_message_subscribe;
}

}  // namespace blender::ed::sculpt_paint
