program test_isomap_callback
 use sklearn_common,only:dp,require
 use sklearn_manifold,only:isomap
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_pairwise_distances,only:pairwise_distances
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,search_pairwise
 use sklearn_search,only:grid_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(isomap)::model,reference
 type(pipeline)::pipe
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(composition_matrix)::mapped
 type(csr_matrix)::wide
 class(*),allocatable::copy
 real(dp)::x(18,3),q(4,3),high(18,17),highq(4,17)
 real(dp),allocatable::z(:,:),expected(:,:),d(:,:),dq(:,:)
 integer::i
 character(32)::guard
 call get_command_argument(1,guard)
 do i=1,18;x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];end do
 q=x(:4,:)+.013_dp
 model%n_neighbors=4;model%eigen_solver='dense';model%metric='precomputed';model%metric_function=>metric
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  z=model%fit_transform(wide);call require(all(shape(z)==[64,2]),'Isomap callback dimensions')
  print *,'Isomap callable distances without dense feature table';stop
 end if
 if(guard=='nonfinite')then;model%metric_function=>bad;call model%fit(x);error stop 'nonfinite metric accepted';end if
 d=pairwise_distances(x,metric=metric);dq=pairwise_distances(q,x,metric=metric)
 reference=model;nullify(reference%metric_function);expected=reference%fit_transform(d);z=model%fit_transform(x)
 call require(maxval(abs(z-expected))<1.e-10_dp,'Isomap callable train distances')
 expected=reference%transform(dq);z=model%transform(q)
 call require(maxval(abs(z-expected))<1.e-10_dp,'Isomap callback query transform')
 if(guard=='tree_query')then;z=model%transform(csr_from_dense(q));error stop 'Source tree CSR query accepted';end if
 model%metric_function=>other;model%metric='euclidean';z=model%transform(q)
 call require(maxval(abs(z-expected))<1.e-10_dp,'query uses fitted callback snapshot')
 call clone_model(model,copy)
 select type(copy)
 type is(isomap)
  call require(associated(copy%metric_function,other).and..not.allocated(copy%embedding_).and.copy%n_features_in_==0,'Isomap callback clone constructor')
 end select
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param('precomputed')
 call set_search_params(model,settings)
 call require(.not.associated(model%metric_function).and..not.search_pairwise(model),'Source Isomap precomputed tag stays false')
 z=model%transform(q);call require(maxval(abs(z-expected))<1.e-10_dp,'setter leaves fitted query metric unchanged')
 settings%items(1)%value=param(metric);call set_search_params(model,settings)
 call model%fit(csr_from_dense(x));z=model%transform(csr_from_dense(q))
 call require(maxval(abs(z-expected))<1.e-10_dp,'CSR training and CSR query callbacks')
 z=model%transform(q);call require(maxval(abs(z-expected))<1.e-10_dp,'CSR training and dense query callbacks')
 high=0;high(:,:3)=x;highq=0;highq(:,:3)=q
 call model%fit(high);z=model%transform(csr_from_dense(highq))
 call require(maxval(abs(z-expected))<1.e-10_dp,'dense auto-brute fit permits sparse callback queries')
 allocate(pipe%steps(1));pipe%steps(1)%name='map';allocate(pipe%steps(1)%model,source=model)
 if(guard=='weights')then;z=pipe%fit_transform(x,sample_weight=[(1._dp,i=1,18)]);error stop 'weights guard';end if
 mapped=pipe%fit_transform_mixed(csr_from_dense(x));mapped=pipe%transform_mixed(csr_from_dense(q))
 call require(maxval(abs(mapped%dense-expected))<1.e-10_dp,'Isomap callback CSR pipeline transform')
 if(guard=='empty_radius')then
  model%n_neighbors=0;model%radius=.05_dp;call model%fit(csr_from_dense(x));z=model%transform(q+1000);error stop 'empty radius query'
 end if
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__metric';search%param_grid(1)%axes(1)%values=[param(metric),param('euclidean')]
 search%cv=3;search%scorer_func=>score
 if(guard=='precomputed_search')then
  search%param_grid(1)%axes(1)%values=[param('precomputed')];call search%fit(d);error stop 'Source precomputed CV rejection'
 end if
 call search%fit(x);z=search%transform(q);call require(all(shape(z)==[4,2]),'Isomap callback typed search transform')
 print *,'Isomap callable dense/CSR fitting, query snapshots, clones and searches PASS'
contains
 real(dp)function metric(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  integer::j
  v=0;do j=1,size(a);v=v+real(mod(j-1,3)+1,dp)*abs(a(j)-b(j));end do
 end function
 real(dp)function other(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=sqrt(sum((a-b)**2))
 end function
 real(dp)function bad(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=ieee_value(0._dp,ieee_quiet_nan)
 end function
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(isomap);v=-real(m%n_components,dp)
  type is(pipeline);v=objective(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=objective(model)
 end function
end program
