program reference_dbscan_metrics
 use sklearn_common,only:dp
 use sklearn_dbscan,only:dbscan
 use sklearn_sparse,only:csr_matrix
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 type(dbscan)::model
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:),weights(:),components(:,:)
 integer::n,p,storage,weighted,nnz,i,status,variant,j
 do
  read(*,*,iostat=status)n,p,storage,weighted,model%metric,model%algorithm,model%eps,model%p, &
   model%min_samples,model%leaf_size,variant
  if(status/=0)exit
  model%metric_params=neighbor_metric_parameters();nullify(model%metric_function);model%p_none=.false.
  select case(variant)
  case(1);model%metric_params%p=3._dp;model%metric_params%w=[(real(j,dp)/p,j=1,p)]
  case(2);model%metric_params%v=[(real(j,dp),j=1,p)]
  case(3)
   allocate(model%metric_params%vi(p,p));model%metric_params%vi=0
   do j=1,p;model%metric_params%vi(j,j)=1._dp/j;end do
  case(4);model%p_none=.true.;model%metric_params%p=3._dp
  case(5,7);model%p_none=.true.
  case(6);model%metric_function=>custom_distance
  end select
  allocate(x(n,p),weights(n))
  do i=1,n;read(*,*)x(i,:);end do
  read(*,*)weights
  if(storage==1)then
   read(*,*)nnz
   sparse%n_rows=n;sparse%n_cols=p
   if(allocated(sparse%data))deallocate(sparse%indptr,sparse%indices,sparse%data)
   allocate(sparse%indptr(n+1),sparse%indices(nnz),sparse%data(nnz))
   read(*,*)sparse%indptr
   read(*,*)sparse%indices
   read(*,*)sparse%data
   if(weighted==1)then
    call model%fit(sparse,weights)
   else
    call model%fit(sparse)
   end if
   if(allocated(model%components_csr_))then
    components=model%components_csr_%to_dense()
   else
    components=model%components_
   end if
  else
   if(weighted==1)then
    call model%fit(x,weights)
   else
    call model%fit(x)
   end if
   components=model%components_
  end if
  write(*,'(i0,1x,i0,1x,a)')size(model%core_sample_indices_),model%n_features_in_,trim(model%fit_method_)
  write(*,'(*(i0,1x))')model%labels_
  write(*,'(*(i0,1x))')model%core_sample_indices_
  write(*,'(*(es26.17e3,1x))')transpose(components)
  if(allocated(model%components_csr_))then
   write(*,'(*(es26.17e3,1x))')model%components_csr_%data
   write(*,'(*(i0,1x))')model%components_csr_%indices
   write(*,'(*(i0,1x))')model%components_csr_%indptr
  else
   write(*,*)
   write(*,*)
   write(*,*)
  end if
  deallocate(x,weights)
 end do
contains
 function custom_distance(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))
 end function
end program
