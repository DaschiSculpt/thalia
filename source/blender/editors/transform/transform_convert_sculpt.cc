/* SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edtransform
 */

#include <cmath>

#include "MEM_guardedalloc.h"

#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector_c.hh"

#include "BKE_context.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"
#include "BKE_object_types.hh"
#include "BKE_paint.hh"
#include "BKE_report.hh"

#include "ED_sculpt.hh"

#include "transform.hh"
#include "transform_convert.hh"

namespace blender::ed::transform {

/* -------------------------------------------------------------------- */
/** \name Sculpt Transform Creation
 * \{ */

struct SculptTransData {
  float3 init_pivot_pos = float3(0.0f);
  math::Quaternion init_pivot_rot = math::Quaternion::identity();
  float2 init_mval = float2(0.0f);
  float3 scale = float3(1.0f);
  float4x4 prev_total_delta = float4x4::identity();
  bool gizmo_only = false;
  bool started = false;
};

static void free_sculpt_trans_data(TransInfo * /*t*/,
                                   TransDataContainer * /*tc*/,
                                   TransCustomData *custom_data)
{
  SculptTransData *state = static_cast<SculptTransData *>(custom_data->data);
  MEM_delete(state);
  custom_data->data = nullptr;
}

static void cancel_sculpt_trans(bContext *C, Object &ob, SculptTransData &state)
{
  Mesh &mesh = *id_cast<Mesh *>(ob.data);
  bke::paint::pivot_pos_set(mesh, state.init_pivot_pos);
  bke::paint::pivot_rot_set(mesh, state.init_pivot_rot);
  if (!state.gizmo_only && state.started) {
    sculpt_paint::transform_cancel(C, ob);
    state.started = false;
  }
}

static void createTransSculpt(bContext *C, TransInfo *t)
{
  TransData *td;
  TransDataExtension *td_ext;

  Scene *scene = t->scene;
  if (!BKE_id_is_editable(t->bmain, &scene->id)) {
    BKE_report(t->reports, RPT_ERROR, "Cannot create transform on linked data");
    return;
  }

  BKE_view_layer_synced_ensure(*t->bmain, t->scene, t->view_layer);
  Object &ob = *BKE_view_layer_active_object_get(t->view_layer);
  Mesh &mesh = *id_cast<Mesh *>(ob.data);
  const ToolSettings &ts = *CTX_data_tool_settings(C);
  const bool gizmo_only = (ts.transform_flag & SCE_XFORM_SCULPT_PIVOT) != 0;

  if (t->mode != TFM_DUMMY && !gizmo_only) {
    if (!sculpt_paint::shape_key_check(ob, t->reports) ||
        !sculpt_paint::sculpt_layer_check(ob, t->reports))
    {
      return;
    }
  }

  const float3 init_pivot_pos = bke::paint::pivot_pos_get(mesh);
  const math::Quaternion init_pivot_rot = bke::paint::pivot_rot_get(mesh);
  bke::paint::pivot_rot_set(mesh, init_pivot_rot);

  SculptTransData *state = MEM_new<SculptTransData>(__func__);
  state->init_pivot_pos = init_pivot_pos;
  state->init_pivot_rot = init_pivot_rot;
  state->init_mval = float2(t->mval[0], t->mval[1]);
  state->gizmo_only = gizmo_only;

  {
    BLI_assert(t->data_container_len == 1);
    TransDataContainer *tc = t->data_container;
    tc->data_len = 1;
    tc->is_active = true;
    td = tc->data = MEM_new_zeroed<TransData>(__func__);
    td_ext = tc->data_ext = MEM_new_zeroed<TransDataExtension>(__func__);
    tc->custom.type.data = state;
    tc->custom.type.free_cb = free_sculpt_trans_data;
  }

  td->flag = TD_SELECTED;
  copy_v3_v3(td->center, mesh.sculpt_pivot_pos);
  mul_m4_v3(ob.object_to_world().ptr(), td->center);

  td->loc = mesh.sculpt_pivot_pos;
  copy_v3_v3(td->iloc, mesh.sculpt_pivot_pos);

  float obmat_inv[3][3];
  copy_m3_m4(obmat_inv, ob.object_to_world().ptr());
  invert_m3(obmat_inv);

  td_ext->rot = nullptr;
  td_ext->rotAxis = nullptr;
  td_ext->rotAngle = nullptr;
  td_ext->quat = mesh.sculpt_pivot_rot;
  copy_m4_m4(td_ext->obmat, ob.object_to_world().ptr());
  copy_m3_m3(td_ext->l_smtx, obmat_inv);
  copy_m3_m4(td_ext->r_mtx, ob.object_to_world().ptr());
  copy_m3_m3(td_ext->r_smtx, obmat_inv);

  copy_qt_qt(td_ext->iquat, mesh.sculpt_pivot_rot);
  td_ext->rotOrder = ROT_MODE_QUAT;

  td_ext->scale = state->scale;
  copy_v3_v3(td_ext->iscale, state->scale);

  copy_m3_m3(td->smtx, obmat_inv);
  copy_m3_m4(td->mtx, ob.object_to_world().ptr());
  copy_m3_m4(td->axismtx, ob.object_to_world().ptr());
  normalize_m3(td->axismtx);

  BLI_assert(!(t->options & CTX_PAINT_CURVE));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Recalc Data object
 * \{ */

static void recalcData_sculpt(TransInfo *t)
{
  BKE_view_layer_synced_ensure(*t->bmain, t->scene, t->view_layer);
  Object *ob = BKE_view_layer_active_object_get(t->view_layer);
  SculptTransData *state = static_cast<SculptTransData *>(t->data_container->custom.type.data);
  if (state == nullptr || ob == nullptr || ob->type != OB_MESH ||
      ob->runtime->sculpt_session == nullptr)
  {
    return;
  }

  if (t->state == TRANS_CANCEL) {
    cancel_sculpt_trans(t->context, *ob, *state);
    return;
  }

  if (state->gizmo_only || t->mode == TFM_DUMMY) {
    return;
  }

  Mesh &mesh = *id_cast<Mesh *>(ob->data);
  const float3 curr_pivot_pos = bke::paint::pivot_pos_get(mesh);
  const math::Quaternion curr_pivot_rot = bke::paint::pivot_rot_get(mesh);
  const math::Quaternion delta_rot = math::normalize(curr_pivot_rot *
                                                     math::conjugate(state->init_pivot_rot));
  const float4x4 total_delta = math::from_loc_rot_scale<float4x4>(
                                   curr_pivot_pos, delta_rot, state->scale) *
                               math::from_location<float4x4>(-state->init_pivot_pos);

  if (!state->started) {
    if (total_delta == float4x4::identity()) {
      return;
    }
    bke::paint::pivot_pos_set(mesh, state->init_pivot_pos);
    bke::paint::pivot_rot_set(mesh, state->init_pivot_rot);
    sculpt_paint::transform_begin(t->context, *ob, state->init_mval, t->undo_name);
    bke::paint::pivot_pos_set(mesh, curr_pivot_pos);
    bke::paint::pivot_rot_set(mesh, curr_pivot_rot);
    state->started = true;
  }

  float4x4 step_delta = float4x4::identity();
  if (std::abs(math::determinant(float3x3(total_delta))) > 1e-12f) {
    step_delta = total_delta * math::invert(state->prev_total_delta);
    state->prev_total_delta = total_delta;
  }
  sculpt_paint::transform_update_from_delta(
      t->context, *ob, total_delta, step_delta, state->init_pivot_pos, curr_pivot_pos);
}

static void special_aftertrans_update__sculpt(bContext *C, TransInfo *t)
{
  SculptTransData *state = static_cast<SculptTransData *>(t->data_container->custom.type.data);
  if (state == nullptr) {
    return;
  }

  BKE_view_layer_synced_ensure(*t->bmain, t->scene, t->view_layer);
  Object *ob = BKE_view_layer_active_object_get(t->view_layer);
  if (ob == nullptr || ob->type != OB_MESH || ob->runtime->sculpt_session == nullptr) {
    return;
  }
  BLI_assert(!(t->options & CTX_PAINT_CURVE));
  const bool is_confirmed = (t->state != TRANS_CANCEL) && (t->mode != TFM_DUMMY);

  if (!is_confirmed) {
    cancel_sculpt_trans(C, *ob, *state);
    return;
  }

  if (state->gizmo_only || !state->started) {
    sculpt_paint::transform_finish_pivot_only(
        C, *ob, state->init_pivot_pos, state->init_pivot_rot, t->undo_name, true);
  }
  else {
    sculpt_paint::transform_end(C, *ob);
    state->started = false;
  }
}

/** \} */

TransConvertTypeInfo TransConvertType_Sculpt = {
    /*flags*/ 0,
    /*create_trans_data*/ createTransSculpt,
    /*recalc_data*/ recalcData_sculpt,
    /*special_aftertrans_update*/ special_aftertrans_update__sculpt,
};

}  // namespace blender::ed::transform
