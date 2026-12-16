program reference_optics_callables
 use sklearn_common,only:dp,require
 use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(optics)::model
 type(optics_graph_result)::graph
 type(csr_matrix)::sparse,saved
 real(dp),allocatable::x(:,:),original(:,:)
 integer::n,p,layout,variant,i,k,ios,fraction,nz
 do
  read(*,*,iostat=ios)n,p,layout,variant,model%algorithm,model%max_eps,k,fraction,model%cluster_method
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  original=x;model%metric='precomputed';model%metric_function=>distance;model%leaf_size=3
  model%min_samples=k;model%min_samples_fraction=-1
  if(fraction==1)model%min_samples_fraction=.2_dp
  if(layout>0)then
   if(allocated(sparse%data))deallocate(sparse%data,sparse%indices,sparse%indptr)
   read(*,*)nz;sparse%n_rows=n;sparse%n_cols=p
   allocate(sparse%data(nz),sparse%indices(nz),sparse%indptr(n+1))
   read(*,*)sparse%indptr;read(*,*)sparse%indices;read(*,*)sparse%data
   saved=sparse;call model%fit(sparse)
   if(fraction==1)then
    graph=compute_optics_graph(sparse,.2_dp,model%max_eps,algorithm=model%algorithm,leaf_size=3,distance=distance)
   else
    graph=compute_optics_graph(sparse,k,model%max_eps,algorithm=model%algorithm,leaf_size=3,distance=distance)
   end if
   call require(all(saved%data==sparse%data).and.all(saved%indices==sparse%indices).and.all(saved%indptr==sparse%indptr),'callback fit changed CSR input')
  else
   call model%fit(x)
   if(fraction==1)then
    graph=compute_optics_graph(x,.2_dp,model%max_eps,distance=distance,algorithm=model%algorithm,leaf_size=3)
   else
    graph=compute_optics_graph(x,k,model%max_eps,distance=distance,algorithm=model%algorithm,leaf_size=3)
   end if
   call require(all(x==original),'callback fit changed dense input')
  end if
  write(*,'(*(i0,1x))')model%ordering_
  write(*,'(*(es26.17e3,1x))')model%core_distances_
  write(*,'(*(es26.17e3,1x))')model%reachability_
  write(*,'(*(i0,1x))')model%predecessor_
  write(*,'(*(i0,1x))')model%labels_
  write(*,'(*(i0,1x))')transpose(model%cluster_hierarchy_)
  write(*,'(*(i0,1x))')graph%ordering
  write(*,'(*(es26.17e3,1x))')graph%core_distances
  write(*,'(*(es26.17e3,1x))')graph%reachability
  write(*,'(*(i0,1x))')graph%predecessor
  deallocate(x)
 end do
contains
 function distance(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v,d
  integer::j
  v=0
  do j=1,size(a)
   d=a(j)-b(j)
   if(variant==0)then;v=v+d*d
   else;v=v+real(j,dp)/(size(a)+1)*abs(d);end if
  end do
  if(variant==0)v=sqrt(v)
  if(variant==2)v=1+v
  if(variant==3)v=v+.01_dp*(a(1)-b(1))
 end function
end program
