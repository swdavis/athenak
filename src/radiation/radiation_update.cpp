//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_update.cpp
//  \brief Performs update of Radiation conserved variables (i0) for each stage of
//   explicit SSP RK integrators (e.g. RK1, RK2, RK3). Update uses weighted average and
//   partial time step appropriate to stage.
//  Explicit (not implicit) radiation source terms are included in this update.

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "srcterms/srcterms.hpp"
#include "radiation.hpp"
#include "radiation/radiation_tetrad.hpp"

namespace radiation {
//----------------------------------------------------------------------------------------
//! \fn  void Hydro::Update
//  \brief Explicit RK update of flux divergence and physical source terms

TaskStatus Radiation::RKUpdate(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  int nang1 = prgeo->nangles - 1;
  int nmb1 = pmy_pack->nmb_thispack - 1;

  auto &mbsize  = pmy_pack->pmb->mb_size;

  bool &multi_d = pmy_pack->pmesh->multi_d;
  bool &three_d = pmy_pack->pmesh->three_d;

  Real &gam0 = pdriver->gam0[stage-1];
  Real &gam1 = pdriver->gam1[stage-1];
  Real beta_dt = (pdriver->beta[stage-1])*(pmy_pack->pmesh->dt);

  auto &i0_ = i0;
  auto &i1_ = i1;
  auto &flx1 = iflx.x1f;
  auto &flx2 = iflx.x2f;
  auto &flx3 = iflx.x3f;

  auto &nh_c_ = nh_c;
  auto &tt = tet_c;
  auto &tc = tetcov_c;

  auto &angular_fluxes_ = angular_fluxes;
  auto &divfa_ = divfa;

  auto &excise = pmy_pack->pcoord->coord_data.bh_excise;
  auto &rad_mask_ = pmy_pack->pcoord->excision_floor;
  Real &n_0_floor_ = n_0_floor;

  auto &ergo_mask = pmy_pack->pcoord->ergosphere_mask;

  par_for("r_update",DevExeSpace(),0,nmb1,0,nang1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    // ergosphere cells are handled by RKUpdateEq9
    if (excise && ergo_mask(m,k,j,i)) return;

    // spatial fluxes
    Real divf_s = (flx1(m,n,k,j,i+1) - flx1(m,n,k,j,i))/mbsize.d_view(m).dx1;
    if (multi_d) {
      divf_s += (flx2(m,n,k,j+1,i) - flx2(m,n,k,j,i))/mbsize.d_view(m).dx2;
    }
    if (three_d) {
      divf_s += (flx3(m,n,k+1,j,i) - flx3(m,n,k,j,i))/mbsize.d_view(m).dx3;
    }
    i0_(m,n,k,j,i) = gam0*i0_(m,n,k,j,i)+gam1*i1_(m,n,k,j,i)-beta_dt*divf_s;

    // angular fluxes
    if (angular_fluxes_) { i0_(m,n,k,j,i) -= beta_dt*divfa_(m,n,k,j,i); }

    // zero intensity if negative
    Real n0  = tt(m,0,0,k,j,i);
    Real n_0 = tc(m,0,0,k,j,i)*nh_c_.d_view(n,0) + tc(m,1,0,k,j,i)*nh_c_.d_view(n,1) +
               tc(m,2,0,k,j,i)*nh_c_.d_view(n,2) + tc(m,3,0,k,j,i)*nh_c_.d_view(n,3);
    i0_(m,n,k,j,i) = n0*n_0*fmax((i0_(m,n,k,j,i)/(n0*n_0)), 0.0);

    // handle excision
    // NOTE(@pdmullen): excision criterion are not finalized.  The below zeroes all
    // intensities within rks <= 1.0 and zeroes intensities within angles where n_0
    // is about zero.  This needs future attention.
    if (excise) {
      if (rad_mask_(m,k,j,i) || fabs(n_0) < n_0_floor_) { i0_(m,n,k,j,i) = 0.0; }
    }
  });
  RKUpdateEq9(pdriver, stage);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus Radiation::RKUpdateEq9
//! \brief RK update using the gray form of Paper 1 Eq. (9) for ergosphere cells.
//!
//! Eq. (9) evolves I directly (not n_t I as in Eq. 13), making it stable where n_t
//! changes sign inside the ergosphere.  The update is expressed in terms of
//! Q9 = n0 * I_prim = i0 / n_0, where n0 = tet_c(m,0,0,...) and
//! n_0 = sum_a tetcov_c(m,a,0,...)*nh_c(n,a).  Spatial fluxes come from iflx_eq9
//! (computed in CalculateFluxes).  The angular flux is approximated as divfa/n_0.
//! A redshift source (n_nu/nu)*I_prim is added from the Ricci coefficients.
//!
//! This function is a no-op unless bh_excise=true (Step 7 guard).  It processes only
//! cells where ergosphere_mask=true; non-ergosphere cells are handled by RKUpdate.
//! Called directly from RKUpdate (Step 5); no separate task slot is needed.

TaskStatus Radiation::RKUpdateEq9(Driver *pdriver, int stage) {
  if (!(pmy_pack->pcoord->coord_data.bh_excise)) return TaskStatus::complete;

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nang1 = prgeo->nangles - 1;
  int nmb1 = pmy_pack->nmb_thispack - 1;

  auto &mbsize   = pmy_pack->pmb->mb_size;
  bool &multi_d  = pmy_pack->pmesh->multi_d;
  bool &three_d  = pmy_pack->pmesh->three_d;

  Real gam0    = pdriver->gam0[stage-1];
  Real gam1    = pdriver->gam1[stage-1];
  Real beta_dt = (pdriver->beta[stage-1])*(pmy_pack->pmesh->dt);

  auto &i0_  = i0;
  auto &i1_  = i1;
  auto &nh_c_ = nh_c;
  auto &tt    = tet_c;
  auto &tc    = tetcov_c;

  auto &angular_fluxes_ = angular_fluxes;
  auto &divfa_ = divfa;
  auto &flx1_eq9 = iflx_eq9.x1f;
  auto &flx2_eq9 = iflx_eq9.x2f;
  auto &flx3_eq9 = iflx_eq9.x3f;

  auto &ergo     = pmy_pack->pcoord->ergosphere_mask;
  bool  excise   = pmy_pack->pcoord->coord_data.bh_excise;
  auto &rad_mask_ = pmy_pack->pcoord->excision_floor;
  Real  n_0_floor_ = n_0_floor;

  auto &flat = pmy_pack->pcoord->coord_data.is_minkowski;
  auto &spin = pmy_pack->pcoord->coord_data.bh_spin;
  auto &size = pmy_pack->pmb->mb_size;

  par_for("r_update_eq9",DevExeSpace(),0,nmb1,0,nang1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    // only update cells inside the ergosphere
    if (!(ergo(m,k,j,i))) return;

    // --- spatial flux divergence from Eq. (9) fluxes ---
    Real divf_s = (flx1_eq9(m,n,k,j,i+1) - flx1_eq9(m,n,k,j,i))/mbsize.d_view(m).dx1;
    if (multi_d) {
      divf_s += (flx2_eq9(m,n,k,j+1,i) - flx2_eq9(m,n,k,j,i))/mbsize.d_view(m).dx2;
    }
    if (three_d) {
      divf_s += (flx3_eq9(m,n,k+1,j,i) - flx3_eq9(m,n,k,j,i))/mbsize.d_view(m).dx3;
    }

    // --- n0, n_0, and the Eq. (9) conserved Q9 = n0 * I_prim = i0 / n_0 ---
    Real n0  = tt(m,0,0,k,j,i);
    Real n_0 = tc(m,0,0,k,j,i)*nh_c_.d_view(n,0) + tc(m,1,0,k,j,i)*nh_c_.d_view(n,1)
             + tc(m,2,0,k,j,i)*nh_c_.d_view(n,2) + tc(m,3,0,k,j,i)*nh_c_.d_view(n,3);

    // guard: apply excision before any division by n_0.  RKUpdate no longer runs on
    // ergosphere cells, so we must replicate its excision logic here.
    if (excise && (rad_mask_(m,k,j,i) || fabs(n_0) < n_0_floor_)) {
      i0_(m,n,k,j,i) = 0.0;
      return;
    }

    Real Q9_old = i0_(m,n,k,j,i) / n_0;
    Real Q9_stg = i1_(m,n,k,j,i) / n_0;  // stationary tetrad: n_0 same at stage 1

    // --- Eq. (9) angular flux: approximate divfa_eq9 = divfa / n_0 ---
    // Guard against small |n_0| (same n_0_floor used in RKUpdate excision)
    Real divfa_eq9 = 0.0;
    if (angular_fluxes_ && fabs(n_0) > n_0_floor_) {
      divfa_eq9 = divfa_(m,n,k,j,i) / n_0;
    }

    // --- redshift source: (n_nu/nu) * I_prim ---
    // n_nu/nu = -sum_{a,b} nh_c(a) * nh_c(b) * omega[0][a][b]  (Paper 1 Eq. 8)
    Real &x1min = size.d_view(m).x1min; Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
    Real &x2min = size.d_view(m).x2min; Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
    Real &x3min = size.d_view(m).x3min; Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat, spin, glower, gupper);
    Real dgx[4][4], dgy[4][4], dgz[4][4];
    ComputeMetricDerivatives(x1v, x2v, x3v, flat, spin, dgx, dgy, dgz);
    Real e_tet[4][4], e_cov[4][4], omega[4][4][4];
    ComputeTetrad(x1v, x2v, x3v, flat, spin, glower, gupper, dgx, dgy, dgz,
                  e_tet, e_cov, omega);

    Real nnu_over_nu = 0.0;
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 4; ++b) {
        nnu_over_nu -= nh_c_.d_view(n,a) * nh_c_.d_view(n,b) * omega[0][a][b];
      }
    }
    Real I_prim  = i0_(m,n,k,j,i) / (n0 * n_0);
    Real source  = nnu_over_nu * I_prim;

    // --- Eq. (9) RK update for Q9 ---
    Real Q9_new = gam0*Q9_old + gam1*Q9_stg
                - beta_dt*(divf_s + divfa_eq9)
                + beta_dt*source;

    // convert back: i0 = Q9_new * n_0 = n0 * I_prim_new * n_0
    i0_(m,n,k,j,i) = Q9_new * n_0;

    // positivity: enforce I_prim = i0/(n0*n_0) >= 0
    i0_(m,n,k,j,i) = n0*n_0*fmax((i0_(m,n,k,j,i)/(n0*n_0)), 0.0);

    // excision (same criterion as RKUpdate)
    if (excise) {
      if (rad_mask_(m,k,j,i) || fabs(n_0) < n_0_floor_) { i0_(m,n,k,j,i) = 0.0; }
    }
  });
  return TaskStatus::complete;
}

} // namespace radiation
