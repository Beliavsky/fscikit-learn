program test_agglomeration_metrics
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:agglomerative_clustering,feature_agglomeration
 use sklearn_hierarchy,only:linkage_tree,hierarchy_result
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search,only:grid_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag
 implicit none
 type(agglomerative_clustering)::model,empty
 type(feature_agglomeration)::features
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(hierarchy_result)::tree,other
 type(csr_matrix)::sparse
 real(dp)::x(12,3),g(12,12)
 real(dp),allocatable::large(:,:),z(:,:)
 logical::flags(size(ieee_all)),after(size(ieee_all))
 integer::i,j,n,matrix_calls,point_calls,variant
 character(32)::guard
 do i=1,12;x(i,:)=[real(i,dp),real(i*i,dp)/10,real(mod(i,3),dp)];end do
 matrix_calls=0;point_calls=0;variant=0
 model%linkage='average';model%metric='precomputed';model%metric_function=>point;model%metric_matrix_function=>matrix
 call get_command_argument(1,guard)
 select case(guard)
 case('ward');model%linkage='ward'
 case('short');variant=1
 case('nan');variant=2
 case('point_only');nullify(model%metric_matrix_function)
 case('matrix_only');nullify(model%metric_function);model%connectivity_function=>connect
 case('memory')
  n=4000;allocate(large(n,2));do i=1,n;large(i,:)=[real(i,dp),real(mod(i,17),dp)];end do
  model%connectivity_function=>connect;model%n_clusters=n-1;model%compute_full_tree='false'
  call model%fit(large);call require(matrix_calls==0.and.point_calls==2*(n-1),'CSR metric callback evaluates graph edges only')
  call require(size(model%children_,1)==1,'sparse callable partial tree')
  print *,'Sparse callable metric memory PASS';stop
 end select
 if(len_trim(guard)>0)then;call model%fit(x);error stop 'metric guard missed';end if
 call require(.not.search_pairwise(model),'callback overrides precomputed tag')
 call ieee_get_flag(ieee_all,flags);call ieee_set_flag(ieee_all,.false.)
 call model%fit(x);call ieee_get_flag(ieee_all,after);call require(.not.any(after),'matrix callback restores IEEE flags')
 call ieee_set_flag(ieee_all,flags)
 call require(matrix_calls==1.and.point_calls==0,'unstructured matrix metric signature')
 tree=linkage_tree(x,linkage='average',return_distance=.true.,metric_matrix_function=matrix)
 call require(all(tree%children-1==model%children_),'public matrix metric linkage path')
 call reset_search_clone(model)
 call require(associated(model%metric_function).and.associated(model%metric_matrix_function).and..not.allocated(model%labels_),'clone keeps both callable signatures')
 model%connectivity_function=>connect;matrix_calls=0;point_calls=0;call model%fit(x)
 call require(matrix_calls==0.and.point_calls==22,'structured metric uses directed graph pairs')
 g=0;do i=1,11;g(i,i+1)=1;end do;sparse=csr_from_dense(g)
 tree=linkage_tree(x,sparse,linkage='average',return_distance=.true.,metric_function=point)
 call require(all(tree%children-1==model%children_),'public CSR callable linkage path')
 tree=linkage_tree(x(:,1),sparse,linkage='single',metric_function=point)
 other=linkage_tree(x(:,:1),sparse,linkage='single',metric_function=point)
 call require(all(tree%children==other%children),'vector CSR callable wrapper')
 features%linkage='complete';features%metric_function=>point;features%metric_matrix_function=>matrix
 call features%fit(x);call reset_search_clone(features)
 call require(associated(features%metric_matrix_function).and..not.allocated(features%labels_),'feature clone metric callbacks')
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param(matrix)
 call set_search_params(features,settings)
 call require(associated(features%metric_matrix_function).and..not.associated(features%metric_function),'typed matrix metric')
 settings%items(1)%value=param(point);call set_search_params(model,settings)
 call require(associated(model%metric_function).and..not.associated(model%metric_matrix_function),'typed point metric')
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='metric';search%param_grid(1)%axes(1)%values=[param(point),param(point)]
 search%cv=3;search%scorer_func=>score;call search%fit(x)
 call require(search%best_score_==-2._dp,'structured typed metric search')
 settings%items(1)%value=param('euclidean');call set_search_params(model,settings)
 call require(.not.associated(model%metric_function).and..not.associated(model%metric_matrix_function),'named metric clears callbacks')
 print *,'Agglomerative callable metrics, signatures, clones and searches PASS'
contains
 real(dp)function calculate(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=sum(abs(a-b))
 end function
 real(dp)function point(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  point_calls=point_calls+1;v=calculate(a,b)
 end function
 function matrix(a)result(d)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::d(:,:)
  integer::n,i,j
  n=size(a,1);matrix_calls=matrix_calls+1
  if(variant==1)n=n-1
  allocate(d(n,n+2));d=ieee_value(0._dp,ieee_quiet_nan)
  do i=1,n
   do j=i+1,n;d(i,j)=calculate(a(i,:),a(j,:));end do
  end do
  if(variant==2)d(1,2)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 function connect(a)result(graph)
  real(dp),intent(in)::a(:,:)
  type(composition_matrix)::graph
  integer::j,n
  n=size(a,1);graph%sparse=csr_from_arrays(n,n,[(j,j=1,n),n],[(j,j=2,n)],[(1._dp,j=2,n)])
 end function
 function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=-100
  select type(model);type is(agglomerative_clustering);v=-real(model%n_clusters_,dp);end select
 end function
end program
