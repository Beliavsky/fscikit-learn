program test_agglomeration_connectivity
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_parameter_space,only:parameter_set,parameter_value,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag
 implicit none
 type(agglomerative_clustering)::model
 type(feature_agglomeration)::features
 type(parameter_set)::settings
 type(parameter_value)::owned
 type(csr_matrix)::sparse
 type(grid_search_cv)::grid
 type(randomized_search_cv)::random
 class(*),allocatable::cloned
 real(dp)::x(12,4),g(12,12)
 real(dp),allocatable::seen(:,:),z(:,:),back(:,:),large(:,:)
 logical::flags(size(ieee_all)),after(size(ieee_all))
 integer::i,calls,variant,n
 character(32)::guard
 do i=1,12;x(i,:)=[real(i,dp),real(i*i,dp)/20,real(mod(i,3),dp),real(i,dp)+.01_dp];end do
 calls=0;variant=0;model%connectivity_function=>connect
 call get_command_argument(1,guard)
 select case(guard)
 case('empty');variant=2
 case('both');variant=3
 case('shape');variant=4
 case('nan');variant=5
 case('zero')
  allocate(settings%items(1));settings%items(1)%name='n_clusters';settings%items(1)%value=param(0)
  call set_search_params(model,settings);error stop 'zero accepted'
 case('full_string')
  allocate(settings%items(1));settings%items(1)%name='compute_full_tree';settings%items(1)%value=param('true')
  call set_search_params(model,settings);error stop 'string true accepted'
 case('memory')
  n=4000;allocate(large(n,2));do i=1,n;large(i,:)=[real(i,dp),real(mod(i,17),dp)];end do
  model%connectivity_function=>chain;model%n_clusters=n-1;model%compute_full_tree='false'
  call model%fit(large)
  call require(calls==1.and.size(model%children_,1)==1.and.model%n_connected_components_==1,'sparse callback memory tree')
  print *,'Sparse callback memory PASS';stop
 end select
 if(len_trim(guard)>0)then;call model%fit(x);error stop 'invalid callback accepted';end if
 ! A callable replaces stale static fields and is resolved anew for every fit.
 allocate(model%connectivity(2,2));model%connectivity=0
 call ieee_get_flag(ieee_all,flags);call ieee_set_flag(ieee_all,.false.)
 call model%fit(x);call ieee_get_flag(ieee_all,after)
 call require(.not.any(after),'callback fit restores IEEE flags')
 call ieee_set_flag(ieee_all,flags)
 call require(calls==1.and.all(seen==x).and.model%n_connected_components_==1,'dense callback data and calls')
 call model%fit(x+.2_dp);call require(calls==2.and.all(seen==x+.2_dp),'callback recomputed on refit')
 call reset_search_clone(model)
 call require(associated(model%connectivity_function).and..not.allocated(model%labels_),'Agg clone callback and cleared fit')
 features%connectivity_function=>connect;call features%fit(x)
 call require(all(shape(seen)==[4,12]).and.all(seen==transpose(x)),'feature callback sees transposed fit input')
 z=features%transform(x);back=features%inverse_transform(z)
 call require(all(shape(back)==shape(x)),'feature callback inverse shape')
 call clone_model(features,cloned)
 select type(cloned)
 type is(feature_agglomeration)
  call require(associated(cloned%connectivity_function).and..not.allocated(cloned%labels_),'feature constructor clone')
 class default;error stop 'wrong feature clone type'
 end select
 allocate(settings%items(1));settings%items(1)%name='connectivity';settings%items(1)%value=param(chain)
 call set_search_params(model,settings);call model%fit(x)
 call require(.not.allocated(model%connectivity).and.associated(model%connectivity_function),'typed graph callback transition')
 g=0;do i=1,11;g(i,i+1)=1;end do
 sparse=csr_from_dense(g);owned=param(sparse);sparse%data=0
 settings%items(1)%value=owned;call set_search_params(model,settings);call model%fit(x)
 call require(.not.associated(model%connectivity_function).and.model%n_connected_components_==1,'typed CSR owned copy')
 settings%items(1)%value=param(g);call set_search_params(model,settings)
 call require(allocated(model%connectivity).and..not.allocated(model%connectivity_csr),'typed dense transition')
 settings%items(1)%value=param();call set_search_params(model,settings)
 call require(.not.allocated(model%connectivity).and..not.associated(model%connectivity_function),'None connectivity')
 settings%items(1)%value=param(chain);call set_search_params(features,settings)
 call features%fit(x);call require(associated(features%connectivity_function),'typed feature callback')
 settings%items(1)%name='compute_full_tree';settings%items(1)%value=param(.false.)
 call set_search_params(features,settings);call require(features%compute_full_tree=='false','typed boolean full tree')
 settings%items(1)%value=param('auto');call set_search_params(features,settings)
 model%connectivity_function=>chain;model%metric='precomputed'
 call require(search_pairwise(model),'Agg precomputed pairwise tag');model%metric='euclidean'
 allocate(grid%estimator,source=model);allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(1))
 grid%param_grid(1)%axes(1)%name='n_clusters';grid%param_grid(1)%axes(1)%values=[param(2),param(3)]
 grid%cv=3;grid%scorer_func=>score;call grid%fit(x)
 call require(grid%best_index_==1.and.grid%best_score_==-2._dp,'custom-scored Agg grid search')
 allocate(random%estimator,source=features);random%param_grid=grid%param_grid;random%n_iter=2;random%cv=3;random%scorer_func=>score
 call random%fit(x);call require(random%best_score_==-2._dp,'custom-scored feature randomized search')
 print *,'Agglomeration callback, graph parameters, clones and searches PASS'
contains
 function connect(data)result(graph)
  real(dp),intent(in)::data(:,:)
  type(composition_matrix)::graph
  real(dp),allocatable::a(:,:)
  integer::j,m
  calls=calls+1;seen=data;m=size(data,1)
  if(variant==2)return
  allocate(a(m,m));a=0;do j=1,m-1;a(j,j+1)=1;end do
  if(variant==4)then;graph%dense=a(:m-1,:m-1);return;end if
  if(variant==5)a(1,2)=ieee_value(0._dp,ieee_quiet_nan)
  graph%dense=a
  if(variant==3)graph%sparse=csr_from_dense(a)
 end function
 function chain(data)result(graph)
  real(dp),intent(in)::data(:,:)
  type(composition_matrix)::graph
  integer::m,j
  calls=calls+1;m=size(data,1)
  graph%sparse=csr_from_arrays(m,m,[(j,j=1,m),m],[(j,j=2,m)],[(1._dp,j=2,m)])
 end function
 function score(model,data,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::data(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=-100
  select type(model)
  type is(agglomerative_clustering);v=-real(model%n_clusters_,dp)
  type is(feature_agglomeration);v=-real(model%n_clusters_,dp)
  end select
 end function
end program
