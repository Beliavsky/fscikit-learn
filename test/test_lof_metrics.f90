program test_lof_metrics
 use sklearn_common,only:dp,require
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:get_metric
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(local_outlier_factor)::model,nans,empty
 type(csr_matrix)::g
 real(dp)::x(8,2),q(3,2),missing(3,2)
 real(dp),allocatable::d(:,:),scores(:),baseline(:)
 integer,allocatable::ids(:,:),labels(:)
 integer::i
 logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
 character(32)::guard
 do i=1,8;x(i,:)=[real(i,dp),real(i*i,dp)/50];end do
 q=x([2,5,8],:)
 model%n_neighbors=2;model%novelty=.true.;model%leaf_size=2
 model%metric_params%p=3;model%metric_params%w=[1._dp,2._dp]
 call get_command_argument(1,guard)
 select case(trim(guard))
 case('unfitted');call model%kneighbors(q,d,ids);error stop 'unfitted accepted'
 case('weighted_kd');model%algorithm='kd_tree';call model%fit(x);error stop 'weighted KD accepted'
 case('tree_csr');call model%fit(x);scores=model%score_samples(csr_from_dense(q));error stop 'tree CSR accepted'
 case('default_k')
  model%n_neighbors=20;call model%fit(x);call model%kneighbors(distances=d,indices=ids);error stop 'default clipped silently'
 case('novelty')
  model%novelty=.false.;call model%fit(x);scores=model%score_samples(q);error stop 'novelty false scored'
 end select
 call model%fit(x)
 call require(model%fit_method_=='ball_tree','LOF named weights select BallTree')
 scores=model%score_samples(q)
 call require(all(scores<0).and.all(shape(model%distances_fit_X_)==[8,2]),'LOF caches fitted distances and scores weighted metric')
 baseline=scores;model%metric_params%p=1;model%metric_params%w=99
 scores=model%score_samples(q);call require(all(scores==baseline),'LOF fitted metric parameters are owned snapshots')
 call model%kneighbors(q,d,ids)
 call require(all(ids(:,1)==[2,5,8]).and.all(d(:,1)==0),'LOF explicit neighbor query includes matching training points')
 g=model%kneighbors_graph(n_neighbors=2,mode='connectivity')
 call require(g%n_rows==8.and.g%n_cols==8.and.size(g%data)==16.and.all(g%data==1),'LOF inherited neighbor CSR graph')
 do i=1,8
  call require(.not.any(g%indices(g%indptr(i):g%indptr(i+1)-1)==i),'implicit LOF graph excludes row itself')
 end do
 model=empty;model%novelty=.true.;model%n_neighbors=2;model%metric_object=get_metric('manhattan')
 call model%fit(csr_from_dense(x));scores=model%score_samples_mutable(q)
 call require(all(scores<0).and.model%fit_method_=='brute','LOF CSR metric objects support novelty scores')
 model%n_neighbors=20;call model%fit(x)
 call require(model%n_neighbors_==7,'LOF effective fitting neighbors clip to training size')
 call model%kneighbors(q,d,ids,n_neighbors=model%n_neighbors_)
 call require(all(shape(ids)==[3,7]),'LOF public explicit neighbor override')
 missing=ieee_value(0._dp,ieee_quiet_nan);nans%metric='nan_euclidean';nans%n_neighbors=1;nans%contamination=.2_dp
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
 labels=nans%fit_predict(missing)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
 call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'LOF NaN arithmetic preserves IEEE state')
 call require(all(labels==1).and.all(ieee_is_nan(nans%negative_outlier_factor_)).and.ieee_is_nan(nans%offset_), &
  'Source NaN fit scores retain inlier labels and NaN percentile')
 print *,'LOF metric parameters, objects, neighbor APIs, fitted snapshots and IEEE semantics: PASS'
end program
