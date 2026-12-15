! sklearn 1.6.1 neighbors/_base.py and sparse pairwise reduction dispatch.
! Retained BSD attribution: THIRD_PARTY_NOTICES.md. Native storage adapters: MIT.
module sklearn_neighbor_sparse_query
  use sklearn_common,only:dp,require,check_x
  use sklearn_sparse,only:csr_matrix
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use sklearn_neighbor_gram,only:neighbor_row_norm
  use sklearn_pairwise_reductions,only:row_view,get_row,get_haversine_row,row_distance,extended_distance
  use sklearn_neighbor_functions,only:sort_graph_by_row_values
  use sklearn_neighbor_selection,only:argkmin_order,pairwise_knn_order,neighbor_simultaneous_sort
  use sklearn_pairwise_chunks,only:pairwise_distances_chunked,pairwise_distance_iterator,distance_chunk
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::sparse_neighbor_controls,sparse_kneighbors,sparse_radius_graph
  public::sparse_training_kneighbors
  type::matrix_view
    real(dp),pointer::dense(:,:)=>null()
    type(csr_matrix),pointer::sparse=>null()
    integer::n=0,p=0
  end type
  interface sparse_kneighbors
    module procedure knn_ss,knn_sd,knn_ds
  end interface
  interface sparse_radius_graph
    module procedure radius_ss,radius_sd,radius_ds
  end interface
contains
  subroutine check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'neighbor sparse X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'neighbor sparse X contains NaN or infinity')
  end subroutine
  subroutine sparse_neighbor_controls(x,metric,p,algorithm,leaf_size,n_neighbors,radius,effective)
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::metric,algorithm
    real(dp),intent(in)::p,radius
    integer,intent(in)::leaf_size,n_neighbors
    character(16),intent(out)::effective
    call check_sparse(x)
    call require(any(algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']),'unknown neighbor algorithm')
    call require(n_neighbors>0,'n_neighbors must be positive')
    call require(leaf_size>0,'neighbor leaf_size must be positive')
    call require(.not.ieee_is_nan(p),'neighbor p is NaN');call require(p>0,'neighbor p must be positive')
    call require(.not.ieee_is_nan(radius),'neighbor radius is NaN')
    call require(radius>=0,'neighbor radius must be nonnegative')
    if(algorithm=='kd_tree'.or.algorithm=='ball_tree')then
      call require(any(metric==[character(16)::'minkowski','euclidean','l2','manhattan','cityblock','l1', &
        'chebyshev','infinity','p']),'metric is not supported by requested neighbor tree')
    end if
    effective=metric
    if(metric=='minkowski')then
      if(p==1)effective='manhattan'
      if(p==2)effective='euclidean'
      if(.not.ieee_is_finite(p))effective='chebyshev'
    end if
    call require(any(effective==[character(16)::'euclidean','l2','manhattan','cityblock','l1', &
      'cosine','precomputed']),'unsupported sparse neighbor metric')
    if(effective=='precomputed')then
      call require(x%n_rows==x%n_cols,'precomputed neighbor fit must be square')
      call require(all(x%data>=0),'precomputed neighbor distances must be nonnegative')
    end if
  end subroutine
  logical function l1(metric)
    character(*),intent(in)::metric
    l1=any(metric==[character(16)::'manhattan','cityblock','l1'])
  end function
  function sv(x)result(v)
    type(csr_matrix),target,intent(in)::x
    type(matrix_view)::v
    call check_sparse(x);v%sparse=>x;v%n=x%n_rows;v%p=x%n_cols
  end function
  function dv(x)result(v)
    real(dp),target,intent(in)::x(:,:)
    type(matrix_view)::v
    call check_x(x);v%dense=>x;v%n=size(x,1);v%p=size(x,2)
  end function
  subroutine knn_ss(training,x,distances,indices,k,metric,power)
    type(csr_matrix),target,intent(inout)::training
    type(csr_matrix),target,intent(in)::x
    integer,intent(in)::k
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    type(csr_matrix),target::query
    type(csr_matrix)::unused
    call check_sparse(training);call check_sparse(x)
    call require(x%n_cols==training%n_cols,'neighbor query feature count mismatch')
    call require(k>0.and.k<=training%n_rows,'n_neighbors exceeds training size')
    if(l1(metric).and.(size(training%data)==0.or.size(x%data)==0))then
      ! Source's fallback Manhattan path canonicalizes its fitted CSR matrix.
      if(size(training%data)>0)training=sorted_sparse(training,.true.)
      query=sorted_sparse(x,.true.)
      call query_core(sv(training),sv(query),k,metric,.false.,0._dp,.false.,.false.,distances,indices,unused,power)
    else
      call query_core(sv(training),sv(x),k,metric,.false.,0._dp,.false.,.false.,distances,indices,unused,power)
    end if
  end subroutine
  subroutine knn_sd(training,x,distances,indices,k,metric,power)
    type(csr_matrix),target,intent(in)::training
    real(dp),target,optional,intent(in)::x(:,:)
    integer,intent(in)::k
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    type(csr_matrix)::unused
    if(present(x))then
      call query_core(sv(training),dv(x),k,metric,.false.,0._dp,.false.,.false.,distances,indices,unused,power)
    else
      call query_core(sv(training),sv(training),k,metric,.false.,0._dp,.false.,.true.,distances,indices,unused,power)
    end if
  end subroutine
  subroutine sparse_training_kneighbors(training,distances,indices,k,metric,include_self,power)
    type(csr_matrix),target,intent(in)::training
    integer,intent(in)::k
    character(*),intent(in)::metric
    logical,intent(in)::include_self
    real(dp),optional,intent(in)::power
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    type(csr_matrix)::unused
    call query_core(sv(training),sv(training),k,metric,.false.,0._dp,.false.,.not.include_self, &
      distances,indices,unused,power,same_data=.true.)
  end subroutine
  subroutine knn_ds(training,x,distances,indices,k,metric,power)
    real(dp),target,intent(in)::training(:,:)
    type(csr_matrix),target,intent(in)::x
    integer,intent(in)::k
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    type(csr_matrix)::unused
    call query_core(dv(training),sv(x),k,metric,.false.,0._dp,.false.,.false.,distances,indices,unused,power)
  end subroutine
  function radius_ss(training,x,radius,metric,sort_results,power)result(graph)
    type(csr_matrix),target,intent(inout)::training
    type(csr_matrix),target,intent(in)::x
    real(dp),intent(in)::radius
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    logical,intent(in)::sort_results
    type(csr_matrix)::graph
    type(csr_matrix),target::query
    real(dp),allocatable::d(:,:)
    integer,allocatable::ids(:,:)
    call check_sparse(training);call check_sparse(x)
    call require(x%n_cols==training%n_cols,'neighbor query feature count mismatch')
    call require(.not.ieee_is_nan(radius),'neighbor radius is NaN')
    call require(radius>=0,'neighbor radius must be nonnegative')
    if(l1(metric).and.(size(training%data)==0.or.size(x%data)==0))then
      if(size(training%data)>0)training=sorted_sparse(training,.true.)
      query=sorted_sparse(x,.true.)
      call query_core(sv(training),sv(query),0,metric,.true.,radius,sort_results,.false.,d,ids,graph,power)
    else
      call query_core(sv(training),sv(x),0,metric,.true.,radius,sort_results,.false.,d,ids,graph,power)
    end if
  end function
  function radius_sd(training,x,radius,metric,sort_results,power,include_self)result(graph)
    type(csr_matrix),target,intent(in)::training
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),intent(in)::radius
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    logical,intent(in)::sort_results
    logical,optional,intent(in)::include_self
    logical::exclude
    type(csr_matrix)::graph
    real(dp),allocatable::d(:,:)
    integer,allocatable::ids(:,:)
    if(present(x))then
      call query_core(sv(training),dv(x),0,metric,.true.,radius,sort_results,.false.,d,ids,graph,power)
    else
      exclude=.true.;if(present(include_self))exclude=.not.include_self
      call query_core(sv(training),sv(training),0,metric,.true.,radius,sort_results,exclude,d,ids,graph,power, &
        same_data=.true.)
    end if
  end function
  function radius_ds(training,x,radius,metric,sort_results,power)result(graph)
    real(dp),target,intent(in)::training(:,:)
    type(csr_matrix),target,intent(in)::x
    real(dp),intent(in)::radius
    character(*),intent(in)::metric
    real(dp),optional,intent(in)::power
    logical,intent(in)::sort_results
    type(csr_matrix)::graph
    real(dp),allocatable::d(:,:)
    integer,allocatable::ids(:,:)
    call query_core(dv(training),sv(x),0,metric,.true.,radius,sort_results,.false.,d,ids,graph,power)
  end function
  function iterator(a,b,metric,squared,self_query)result(state)
    type(matrix_view),intent(in)::a,b
    character(*),intent(in)::metric
    logical,optional,intent(in)::squared
    logical,intent(in)::self_query
    type(pairwise_distance_iterator)::state
    if(associated(a%sparse))then
      if(associated(b%sparse))then
        if(self_query)then
          state=pairwise_distances_chunked(a%sparse,metric=metric,working_memory=8._dp,squared=squared)
        else
          state=pairwise_distances_chunked(a%sparse,b%sparse,metric=metric,working_memory=8._dp,squared=squared)
        end if
      else
        state=pairwise_distances_chunked(a%sparse,b%dense,metric=metric,working_memory=8._dp,squared=squared)
      end if
    else
      state=pairwise_distances_chunked(a%dense,b%sparse,metric=metric,working_memory=8._dp,squared=squared)
    end if
  end function
  real(dp)function cpp_distance(a,row_a,b,row_b,power,chebyshev)result(value)
    type(matrix_view),intent(in)::a,b
    integer,intent(in)::row_a,row_b
    real(dp),intent(in)::power
    logical,intent(in)::chebyshev
    integer::i,j,last_i,last_j,ci,cj
    ! Source presents sparse rows first for mixed DenseSparseDatasetsPair.
    if(associated(a%dense))then
      value=cpp_mixed(b,row_b,a,row_a,power,chebyshev);return
    else if(associated(b%dense))then
      value=cpp_mixed(a,row_a,b,row_b,power,chebyshev);return
    end if
    i=a%sparse%indptr(row_a);last_i=a%sparse%indptr(row_a+1)-1
    j=b%sparse%indptr(row_b);last_j=b%sparse%indptr(row_b+1)-1;value=0
    do while(i<=last_i.and.j<=last_j)
      ci=a%sparse%indices(i);cj=b%sparse%indices(j)
      if(ci==cj)then
        call add_term(value,a%sparse%data(i)-b%sparse%data(j),power,chebyshev);i=i+1;j=j+1
      else if(ci<cj)then
        call add_term(value,a%sparse%data(i),power,chebyshev);i=i+1
      else
        call add_term(value,b%sparse%data(j),power,chebyshev);j=j+1
      end if
    end do
    do while(i<=last_i)
      call add_term(value,a%sparse%data(i),power,chebyshev);i=i+1
    end do
    do while(j<=last_j)
      call add_term(value,b%sparse%data(j),power,chebyshev);j=j+1
    end do
  end function
  real(dp)function cpp_mixed(a,row_a,b,row_b,power,chebyshev)result(value)
    type(matrix_view),intent(in)::a,b
    integer,intent(in)::row_a,row_b
    real(dp),intent(in)::power
    logical,intent(in)::chebyshev
    integer::i,j,last_i,ci
    i=a%sparse%indptr(row_a);last_i=a%sparse%indptr(row_a+1)-1;j=1;value=0
    do while(i<=last_i.and.j<=b%p)
      ci=a%sparse%indices(i)
      if(ci==j)then
        call add_term(value,a%sparse%data(i)-b%dense(row_b,j),power,chebyshev);i=i+1;j=j+1
      else if(ci<j)then
        call add_term(value,a%sparse%data(i),power,chebyshev);i=i+1
      else
        call add_term(value,b%dense(row_b,j),power,chebyshev);j=j+1
      end if
    end do
    do while(i<=last_i)
      call add_term(value,a%sparse%data(i),power,chebyshev);i=i+1
    end do
    do while(j<=b%p)
      call add_term(value,b%dense(row_b,j),power,chebyshev);j=j+1
    end do
  end function
  subroutine add_term(value,delta,power,chebyshev)
    real(dp),intent(inout)::value
    real(dp),intent(in)::delta,power
    logical,intent(in)::chebyshev
    if(chebyshev)then
      value=max(value,abs(delta))
    else if(power==1)then
      value=value+abs(delta)
    else if(power==2)then
      value=value+delta*delta
    else
      value=value+abs(delta)**power
    end if
  end subroutine
  function reduction_norms(a)result(values)
    type(matrix_view),intent(in)::a
    real(dp)::values(a%n)
    integer::i,q
    values=0
    do i=1,a%n
      if(associated(a%sparse))then
        do q=a%sparse%indptr(i),a%sparse%indptr(i+1)-1
          values(i)=values(i)+a%sparse%data(q)*a%sparse%data(q)
        end do
      else
        values(i)=neighbor_row_norm(a%dense(i,:))
      end if
    end do
  end function
  real(dp)function mixed_euclidean_middle(a,i,b,j)result(value)
    type(matrix_view),intent(in)::a,b
    integer,intent(in)::i,j
    integer::q,c
    value=0
    ! sklearn _middle_term_sparse_dense_64: multiply by -2 per stored entry.
    if(associated(a%sparse))then
      do q=a%sparse%indptr(i),a%sparse%indptr(i+1)-1
        c=a%sparse%indices(q)
        value=value+(-2*a%sparse%data(q))*b%dense(j,c)
      end do
    else
      do q=b%sparse%indptr(j),b%sparse%indptr(j+1)-1
        c=b%sparse%indices(q)
        value=value+(-2*b%sparse%data(q))*a%dense(i,c)
      end do
    end if
  end function
  real(dp)function cosine_dense_norm(row)result(value)
    real(dp),intent(in)::row(:)
    real(dp)::a,b
    integer::i,n,whole
    n=size(row);whole=n-mod(n,8);a=0;b=0
    do i=1,whole,8
      a=row(i)**2+(row(i+2)**2+(row(i+4)**2+(row(i+6)**2+a)))
      b=row(i+1)**2+(row(i+3)**2+(row(i+5)**2+(row(i+7)**2+b)))
    end do
    do i=whole+1,n,2
      a=a+row(i)**2
      if(i+1<=n)b=b+row(i+1)**2
    end do
    value=a+b
  end function
  function cosine_scales(a)result(values)
    type(matrix_view),intent(in)::a
    real(dp)::values(a%n)
    integer::i,e
    values=0
    do i=1,a%n
      if(associated(a%sparse))then
        do e=a%sparse%indptr(i),a%sparse%indptr(i+1)-1
          values(i)=values(i)+a%sparse%data(e)*a%sparse%data(e)
        end do
        values(i)=sqrt(values(i));if(values(i)==0)values(i)=1
      else
        values(i)=sqrt(cosine_dense_norm(a%dense(i,:)))
        if(values(i)<10*epsilon(1._dp))values(i)=1
      end if
    end do
  end function
  real(dp)function cosine_stored_dot(a,i,scale_a,b,j,scale_b)result(value)
    type(matrix_view),intent(in)::a,b
    integer,intent(in)::i,j
    real(dp),intent(in)::scale_a,scale_b
    integer::e,f,c
    real(dp)::left,right
    value=0
    if(associated(a%sparse))then
      do e=a%sparse%indptr(i),a%sparse%indptr(i+1)-1
        c=a%sparse%indices(e);left=a%sparse%data(e)/scale_a
        if(associated(b%sparse))then
          do f=b%sparse%indptr(j),b%sparse%indptr(j+1)-1
            if(b%sparse%indices(f)/=c)cycle
            right=b%sparse%data(f)/scale_b;value=value+left*right
          end do
        else
          right=b%dense(j,c)/scale_b;value=value+left*right
        end if
      end do
    else
      do f=b%sparse%indptr(j),b%sparse%indptr(j+1)-1
        c=b%sparse%indices(f);left=b%sparse%data(f)/scale_b
        right=a%dense(i,c)/scale_a;value=value+left*right
      end do
    end if
  end function
  subroutine query_core(training,query,k,metric,by_radius,radius,sort_results,self_query,d,ids,graph,power,same_data)
    type(matrix_view),intent(in)::training,query
    integer,intent(in)::k
    character(*),intent(in)::metric
    logical,intent(in)::by_radius,sort_results,self_query
    real(dp),intent(in)::radius
    real(dp),optional,intent(in)::power
    logical,optional,intent(in)::same_data
    real(dp),allocatable,intent(out)::d(:,:)
    integer,allocatable,intent(out)::ids(:,:)
    type(csr_matrix),intent(out)::graph
    type(pairwise_distance_iterator)::state
    type(distance_chunk)::chunk
    type(csr_matrix)::precomputed
    real(dp),allocatable::row_values(:),selected(:),grown_values(:),query_norms(:),training_norms(:)
    integer,allocatable::columns(:),order(:),out_columns(:),grown_columns(:)
    integer::n,m,take,row,i,j,first,last,q,remove,out,used,capacity,next
    logical::identity,fast,squared,squared_output,minkowski,chebyshev,extended,available,modes(size(ieee_all)),flags(size(ieee_all))
    real(dp)::cutoff,value,exponent
    identity=self_query;if(present(same_data))identity=same_data
    n=training%n;m=query%n
    call require(query%p==training%p,'neighbor query feature count mismatch')
    extended=any(metric==[character(16)::'haversine','braycurtis','canberra']).and.associated(training%dense)
    call require(any(metric==[character(16)::'euclidean','l2','manhattan','cityblock','l1','cosine', &
      'precomputed','minkowski','chebyshev']).or.extended.or. &
      (metric=='sqeuclidean'.and.associated(training%dense)), &
      'unsupported sparse neighbor query metric')
    if(by_radius)then
      call require(.not.ieee_is_nan(radius),'neighbor radius is NaN')
      call require(radius>=0,'neighbor radius must be nonnegative')
    else
      call require(k>0.and.k<=n,'n_neighbors exceeds training size')
      if(self_query)call require(k<n,'self query requires fewer neighbors than training samples')
      allocate(d(m,k),ids(m,k))
    end if
    take=k;if(self_query.and..not.by_radius)take=k+1
    squared_output=metric=='sqeuclidean'
    squared=metric=='euclidean'.or.metric=='l2'.or.squared_output
    minkowski=metric=='minkowski';chebyshev=metric=='chebyshev'
    exponent=1
    if(minkowski)then
      exponent=2;if(present(power))exponent=power
      call require(ieee_is_finite(exponent).and.exponent>0,'invalid sparse query Minkowski p')
    end if
    fast=l1(metric).or.squared.or.minkowski.or.chebyshev
    if(associated(training%sparse))fast=fast.and.size(training%sparse%data)>0
    if(associated(query%sparse))fast=fast.and.size(query%sparse%data)>0
    if(metric=='euclidean'.and.associated(training%sparse).and.associated(query%sparse))fast=.false.
    if(metric=='l2')exponent=2
    if(extended)then
      fast=.true.
      if(associated(query%sparse))call require(size(query%sparse%data)>0,'extended sparse query requires stored data')
      if(metric=='haversine')call require(training%p==2,'haversine requires two features')
    end if
    if(minkowski.or.chebyshev)call require(fast,'sparse fallback metric requires nonempty CSR data')
    graph%n_rows=m;graph%n_cols=n;used=0;capacity=0
    if(by_radius)then
      capacity=int(min(1024_int64,int(m,int64)*n))
      allocate(graph%indptr(m+1),graph%data(capacity),graph%indices(capacity));graph%indptr(1)=1
    end if
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    cutoff=radius;if(squared.and..not.squared_output)cutoff=radius*radius
    if(minkowski)cutoff=radius**exponent
    if(extended.and.metric=='haversine')cutoff=sin(.5_dp*radius)**2
    if(extended)then
      allocate(row_values(n));columns=[(j,j=1,n)]
      do row=1,m
        do j=1,n
          row_values(j)=extended_mixed_distance(query,row,training,j,metric)
        end do
        call consume(row_values,columns,.false.)
      end do
    else if(metric=='precomputed'.and.associated(query%sparse))then
      call require(all(query%sparse%data>=0),'precomputed neighbor distances must be nonnegative')
      precomputed=sort_graph_by_row_values(query%sparse,copy=.true.,warn_when_not_sorted=.false.)
      do row=1,m
        first=precomputed%indptr(row);last=precomputed%indptr(row+1)-1
        call consume(precomputed%data(first:last),precomputed%indices(first:last),.true.)
      end do
    else if(metric=='cosine')then
      query_norms=cosine_scales(query);training_norms=cosine_scales(training)
      allocate(row_values(n));columns=[(j,j=1,n)]
      do row=1,m
        do j=1,n
          value=1-cosine_stored_dot(query,row,query_norms(row),training,j,training_norms(j))
          row_values(j)=min(2._dp,max(0._dp,value))
          if(identity.and.row==j)row_values(j)=0
        end do
        call consume(row_values,columns,.false.)
      end do
    else if(metric=='euclidean'.and.associated(query%sparse).and.associated(training%sparse))then
      ! SciPy CSR @ CSR.T multiplies stored entries before summing duplicate columns.
      query_norms=reduction_norms(query);training_norms=reduction_norms(training)
      allocate(row_values(n));columns=[(j,j=1,n)]
      do row=1,m
        do j=1,n
          value=-2*cosine_stored_dot(query,row,1._dp,training,j,1._dp)
          value=value+query_norms(row)
          row_values(j)=max(0._dp,value+training_norms(j))
          if(identity.and.row==j)row_values(j)=0
        end do
        call consume(row_values,columns,.false.)
      end do
    else if(fast.and.squared.and.metric/='l2')then
      query_norms=reduction_norms(query);training_norms=reduction_norms(training)
      allocate(row_values(n));columns=[(j,j=1,n)]
      do row=1,m
        do j=1,n
          value=query_norms(row)+mixed_euclidean_middle(query,row,training,j)
          row_values(j)=max(0._dp,value+training_norms(j))
        end do
        call consume(row_values,columns,.false.)
      end do
    else if(fast.and.(l1(metric).or.minkowski.or.chebyshev.or.metric=='l2'))then
      allocate(row_values(n));columns=[(j,j=1,n)]
      do row=1,m
        do j=1,n
          row_values(j)=cpp_distance(query,row,training,j,exponent,chebyshev)
        end do
        call consume(row_values,columns,.false.)
      end do
    else
      if(metric=='precomputed')call require(all(query%dense>=0),'precomputed neighbor distances must be nonnegative')
      if(squared)then
        state=iterator(query,training,metric,.true.,identity)
      else
        state=iterator(query,training,metric,self_query=identity)
      end if
      columns=[(j,j=1,n)]
      do
        available=state%next(chunk);if(.not.available)exit
        do i=1,size(chunk%distance%values,1)
          row=chunk%distance%start+i;call consume(chunk%distance%values(i,:),columns,.false.)
        end do
      end do
    end if
    if(by_radius)then
      graph%data=graph%data(:used);graph%indices=graph%indices(:used)
    end if
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  contains
    subroutine append(column,value)
      integer,intent(in)::column
      real(dp),intent(in)::value
      if(used==capacity)then
        call require(capacity<huge(1)-1,'neighbor graph exceeds integer capacity')
        next=int(min(int(huge(1)-1,int64),max(16_int64,2_int64*capacity+1)))
        allocate(grown_values(next),grown_columns(next))
        grown_values(:used)=graph%data(:used);grown_columns(:used)=graph%indices(:used)
        call move_alloc(grown_values,graph%data);call move_alloc(grown_columns,graph%indices);capacity=next
      end if
      used=used+1;graph%data(used)=value;graph%indices(used)=column
    end subroutine
    subroutine consume(values,indices,preselected)
      real(dp),intent(in)::values(:)
      integer,intent(in)::indices(:)
      logical,intent(in)::preselected
      integer::at,b,temp
      real(dp)::distance
      if(by_radius)then
        selected=pack(values,values<=cutoff);out_columns=pack(indices,values<=cutoff)
        if(sort_results)then
          if(fast)then
            call neighbor_simultaneous_sort(selected,out_columns)
          else
            ! Stable source fallback radius ordering, including tied distances.
            do at=2,size(selected)
              distance=selected(at);temp=out_columns(at);b=at-1
              do while(b>=1)
                if(selected(b)<=distance)exit
                selected(b+1)=selected(b);out_columns(b+1)=out_columns(b);b=b-1
              end do
              selected(b+1)=distance;out_columns(b+1)=temp
            end do
          end if
        end if
        do q=1,size(selected)
          if(self_query.and.out_columns(q)==row)cycle
          value=selected(q);if(squared.and..not.squared_output)value=sqrt(value)
          if(minkowski)value=value**(1._dp/exponent)
          if(extended.and.metric=='haversine')value=2*asin(sqrt(value))
          call append(out_columns(q),value)
        end do
        graph%indptr(row+1)=used+1
      else
        call require(size(values)>=take,'precomputed neighbor row has insufficient stored edges')
        if(preselected)then
          order=[(q,q=1,take)];selected=values(:take)
        else if(fast)then
          selected=values(:take);order=argkmin_order(values,take,m,selected)
        else
          order=pairwise_knn_order(values,take);selected=values(order)
        end if
        if(squared.and..not.squared_output)selected=sqrt(selected)
        if(minkowski)selected=selected**(1._dp/exponent)
        if(extended.and.metric=='haversine')selected=2*asin(sqrt(selected))
        remove=0
        if(self_query)then
          do q=1,take
            if(indices(order(q))/=row)cycle
            call require(remove==0,'duplicate selected self entries');remove=q
          end do
          if(remove==0)remove=1
        end if
        out=0
        do q=1,take
          if(q==remove)cycle
          out=out+1;d(row,out)=selected(q);ids(row,out)=indices(order(q))
        end do
      end if
    end subroutine
  end subroutine
  function row_source(a)result(view)
    type(matrix_view),intent(in)::a
    type(row_view)::view
    view%dense=>a%dense;view%sparse=>a%sparse;view%n=a%n;view%p=a%p
  end function
  real(dp)function extended_mixed_distance(a,i,b,j,metric)result(value)
    type(matrix_view),intent(in)::a,b
    integer,intent(in)::i,j
    character(*),intent(in)::metric
    type(row_view)::left,right
    real(dp)::u(a%p),v(b%p)
    real(dp)::numerator,denominator,term
    logical::mu(a%p),mv(b%p)
    integer::k,kind,entry,finish,column,index
    left=row_source(a);right=row_source(b)
    if(metric=='haversine')then
      call get_haversine_row(left,i,u);call get_haversine_row(right,j,v)
      value=row_distance(u,v,9,2._dp,.false.,associated(a%sparse),associated(b%sparse))
    else if(metric=='braycurtis'.and.associated(a%sparse).and.associated(b%dense))then
      ! Pinned dist_csr exhausts the row using the exhausted side's next
      ! value. Preserve reads inside owned buffers, including the next row.
      ! At the allocation boundary use the defined remaining-row terms.
      entry=a%sparse%indptr(i);finish=a%sparse%indptr(i+1);column=1
      numerator=0;denominator=0
      do while(entry<finish.and.column<=b%p)
        index=a%sparse%indices(entry)
        if(index==column)then
          numerator=numerator+abs(a%sparse%data(entry)-b%dense(j,column))
          denominator=denominator+(abs(a%sparse%data(entry))+abs(b%dense(j,column)))
          entry=entry+1;column=column+1
        else if(index<column)then
          numerator=numerator+abs(a%sparse%data(entry));denominator=denominator+abs(a%sparse%data(entry))
          entry=entry+1
        else
          numerator=numerator+abs(b%dense(j,column));denominator=denominator+abs(b%dense(j,column))
          column=column+1
        end if
      end do
      if(entry==finish)then
        do while(column<=b%p)
          if(entry<=size(a%sparse%data))then
            term=abs(a%sparse%data(entry))
          else
            term=abs(b%dense(j,column))
          end if
          numerator=numerator+term;denominator=denominator+term;column=column+1
        end do
      else
        do while(entry<finish)
          if(j<b%n)then
            term=abs(b%dense(j+1,1))
          else
            term=abs(a%sparse%data(entry))
          end if
          numerator=numerator+term;denominator=denominator+term;entry=entry+1
        end do
      end if
      value=numerator/denominator
    else
      call get_row(left,i,u);call get_row(right,j,v);mu=.true.;mv=.true.
      if(associated(a%sparse))then
        mu=.false.
        do k=a%sparse%indptr(i),a%sparse%indptr(i+1)-1;mu(a%sparse%indices(k))=.true.;end do
      end if
      if(associated(b%sparse))then
        mv=.false.
        do k=b%sparse%indptr(j),b%sparse%indptr(j+1)-1;mv(b%sparse%indices(k))=.true.;end do
      end if
      kind=10;if(metric=='canberra')kind=11
      value=extended_distance(u,v,kind,associated(a%sparse),associated(b%sparse),mu,mv)
    end if
  end function
end module
